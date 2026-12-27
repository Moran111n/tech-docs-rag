import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.chat import router as chat_router
from app.api.config import router as config_router
from app.config import settings
from app.db.base import Base
from app.db.models import Document, DocumentChunk
from app.db.session import engine, get_db
from app.ingestion.pipeline import ingest_directory, ingest_uploaded_file
from app.llm.client import LLMClient
from app.llm.embeddings import EmbeddingClient
from app.retrieval.cache import QACache
from app.retrieval.reranker import RerankerClient
from app.retrieval.service import RAGService
from app.schemas import (
    DeleteDocumentResponse,
    DocumentSummary,
    HealthResponse,
    IngestDirRequest,
    IngestDirResponse,
    IngestItemResponse,
    QARequest,
    QAResponse,
    SearchRequest,
    SearchResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)

    embedder = EmbeddingClient()
    llm = LLMClient()
    cache = QACache()
    reranker = RerankerClient()
    rag = RAGService(embedder=embedder, llm=llm, cache=cache, reranker=reranker)

    app.state.embedder = embedder
    app.state.llm = llm
    app.state.cache = cache
    app.state.reranker = reranker
    app.state.rag = rag

    try:
        yield
    finally:
        await rag.embedder.aclose()
        await rag.llm.aclose()
        await rag.reranker.aclose()
        await cache.aclose()
        await engine.dispose()


app = FastAPI(
    title="Tech Docs RAG API",
    description="Technical documentation RAG Q&A system powered by FastAPI, PostgreSQL (pgvector), and Redis.",
    version="0.2.0",
    lifespan=lifespan,
)
app.include_router(chat_router)


def require_local_admin(request: Request):
    """Management endpoints are for the local desktop app only."""
    if not request.client or request.client.host not in {"127.0.0.1", "::1", "testclient"}:
        raise HTTPException(status_code=403, detail="管理接口仅限本机使用。")


app.include_router(config_router, dependencies=[Depends(require_local_admin)])


def _get_rag(request: Request) -> RAGService:
    return request.app.state.rag


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health(request: Request, db: AsyncSession = Depends(get_db)):
    rag = _get_rag(request)
    pgvector_version = await db.scalar(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    )
    doc_count = int(await db.scalar(select(func.count(Document.id))) or 0)
    chunk_count = int(await db.scalar(select(func.count(DocumentChunk.id))) or 0)
    stale = await db.scalar(
        select(func.count(Document.id)).where(
            Document.meta["build"]["embedding"].astext.is_distinct_from(rag.embedder.signature)
        )
    )
    redis_ok = await rag.cache.ping()

    return HealthResponse(
        status="ok" if pgvector_version and redis_ok else "degraded",
        postgres="ok",
        pgvector_version=pgvector_version,
        redis="ok" if redis_ok else "unreachable",
        stale_documents=int(stale or 0),
        documents=doc_count,
        chunks=chunk_count,
        embedding_mode=rag.embedder.mode,
        llm_mode=rag.llm.mode,
        rerank_mode=rag.reranker.mode,
    )


@app.post(
    "/api/v1/documents/upload",
    response_model=IngestItemResponse,
    tags=["documents"],
    dependencies=[Depends(require_local_admin)],
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    force: bool = Query(default=False),
    db: AsyncSession = Depends(get_db),
):
    rag = _get_rag(request)
    filename = file.filename or "uploaded.txt"
    raw = await file.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="文件大小不能超过 20 MiB。")
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = await ingest_uploaded_file(
            session=db,
            embedder=rag.embedder,
            filename=filename,
            raw=raw,
            force=force,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if result.status in {"created", "updated"}:
        await rag.cache.bump_version()

    return IngestItemResponse(
        source=result.source,
        status=result.status,
        document_id=result.document_id,
        chunk_count=result.chunk_count,
        embedding_mode=result.embedding_mode,
    )


@app.post(
    "/api/v1/documents/ingest-dir",
    response_model=IngestDirResponse,
    tags=["documents"],
    dependencies=[Depends(require_local_admin)],
)
async def ingest_dir_endpoint(
    request: Request,
    body: IngestDirRequest,
    db: AsyncSession = Depends(get_db),
):
    rag = _get_rag(request)
    target_dir = Path(body.directory or settings.DATA_DIR).resolve()
    if not target_dir.is_relative_to(Path(settings.DATA_DIR).resolve()):
        raise HTTPException(status_code=400, detail="仅支持配置的数据目录及其子目录。")
    try:
        results = await ingest_directory(
            session=db,
            embedder=rag.embedder,
            directory=target_dir,
            force=body.force,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if any(item.status in {"created", "updated"} for item in results):
        await rag.cache.bump_version()

    return IngestDirResponse(
        directory=target_dir.as_posix(),
        processed=len(results),
        results=[
            IngestItemResponse(
                source=r.source,
                status=r.status,
                document_id=r.document_id,
                chunk_count=r.chunk_count,
                embedding_mode=r.embedding_mode,
            )
            for r in results
        ],
    )


@app.get(
    "/api/v1/documents",
    response_model=list[DocumentSummary],
    tags=["documents"],
    dependencies=[Depends(require_local_admin)],
)
async def list_documents(db: AsyncSession = Depends(get_db)):
    stmt = (
        select(
            Document,
            func.count(DocumentChunk.id).label("chunk_count"),
        )
        .outerjoin(DocumentChunk, Document.id == DocumentChunk.document_id)
        .group_by(Document.id)
        .order_by(Document.updated_at.desc())
    )
    rows = (await db.execute(stmt)).all()
    return [
        DocumentSummary(
            id=str(doc.id),
            source=doc.source,
            title=doc.title,
            file_type=doc.file_type,
            chunk_count=int(chunk_count),
            metadata=doc.meta or {},
            created_at=doc.created_at,
            updated_at=doc.updated_at,
        )
        for doc, chunk_count in rows
    ]


@app.delete(
    "/api/v1/documents/{document_id}",
    response_model=DeleteDocumentResponse,
    tags=["documents"],
    dependencies=[Depends(require_local_admin)],
)
async def delete_document(
    request: Request,
    document_id: str,
    db: AsyncSession = Depends(get_db),
):
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid document UUID.") from exc

    doc = await db.get(Document, doc_uuid)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    await db.delete(doc)
    await db.commit()
    await _get_rag(request).cache.bump_version()
    return DeleteDocumentResponse(deleted=True, document_id=document_id)


@app.post("/api/v1/search", response_model=SearchResponse, tags=["retrieval"])
async def search_endpoint(
    request: Request,
    body: SearchRequest,
    db: AsyncSession = Depends(get_db),
):
    rag = _get_rag(request)
    chunks = await rag.search(
        session=db,
        query=body.query,
        top_k=body.top_k,
        source_filter=body.source_filter,
        mode=body.mode,
        use_rerank=body.use_rerank,
    )
    return SearchResponse(
        query=body.query,
        mode=body.mode,
        embedding_mode=rag.embedder.mode,
        rerank_mode=rag.rerank_status(chunks, body.use_rerank),
        results=[c.to_dict() for c in chunks],
    )


@app.post("/api/v1/qa", response_model=QAResponse, tags=["qa"])
async def qa_endpoint(
    request: Request,
    body: QARequest,
    db: AsyncSession = Depends(get_db),
):
    rag = _get_rag(request)
    result = await rag.answer(
        session=db,
        question=body.question,
        top_k=body.top_k,
        source_filter=body.source_filter,
        use_cache=body.use_cache,
    )
    return QAResponse(**result)


@app.post("/api/v1/qa/stream", tags=["qa"])
async def qa_stream_endpoint(
    request: Request,
    body: QARequest,
    db: AsyncSession = Depends(get_db),
):
    rag = _get_rag(request)
    return StreamingResponse(
        rag.stream_answer(
            session=db,
            question=body.question,
            top_k=body.top_k,
            source_filter=body.source_filter,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
