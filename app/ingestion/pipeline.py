from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import Document, DocumentChunk
from app.ingestion.chunker import chunk_document
from app.ingestion.loader import (
    SUPPORTED_EXTENSIONS,
    LoadedDocument,
    load_bytes,
    load_file,
)
from app.llm.embeddings import EmbeddingClient


@dataclass(slots=True)
class IngestResult:
    source: str
    status: str  # "created" | "updated" | "skipped"
    document_id: str
    chunk_count: int
    embedding_mode: str


async def ingest_loaded_document(
    session: AsyncSession,
    embedder: EmbeddingClient,
    doc: LoadedDocument,
    force: bool = False,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    commit: bool = True,
) -> IngestResult:
    existing = await session.scalar(select(Document).where(Document.source == doc.source))

    build = {
        "parser_version": 2,
        "chunk_size": settings.CHUNK_SIZE if chunk_size is None else chunk_size,
        "overlap": settings.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap,
        "embedding": embedder.signature,
    }
    if (existing and not force and existing.content_hash == doc.content_hash
            and (existing.meta or {}).get("build") == build):
        chunk_count = await session.scalar(
            select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == existing.id)
        )
        return IngestResult(
            source=doc.source,
            status="skipped",
            document_id=str(existing.id),
            chunk_count=chunk_count,
            embedding_mode=embedder.mode,
        )

    chunks = chunk_document(
        doc.content,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    embeddings = await embedder.embed_texts([c.content for c in chunks])

    metadata = {**doc.metadata, "build": build, "revision": uuid4().hex}
    if existing:
        existing.title = doc.title
        existing.file_type = doc.file_type
        existing.content_hash = doc.content_hash
        existing.meta = metadata
        await session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == existing.id)
        )
        target_doc = existing
        status = "updated"
    else:
        target_doc = Document(
            source=doc.source,
            title=doc.title,
            file_type=doc.file_type,
            content_hash=doc.content_hash,
            meta=metadata,
        )
        session.add(target_doc)
        await session.flush()
        status = "created"

    session.add_all(
        [
            DocumentChunk(
                document_id=target_doc.id,
                source=doc.source,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                token_count=chunk.token_count,
                meta=chunk.metadata,
                embedding=vector,
            )
            for chunk, vector in zip(chunks, embeddings, strict=True)
        ]
    )
    if commit:
        await session.commit()
    else:
        await session.flush()

    return IngestResult(
        source=doc.source,
        status=status,
        document_id=str(target_doc.id),
        chunk_count=len(chunks),
        embedding_mode=embedder.mode,
    )


async def ingest_uploaded_file(
    session: AsyncSession,
    embedder: EmbeddingClient,
    filename: str,
    raw: bytes,
    source: str | None = None,
    force: bool = False,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> IngestResult:
    doc = load_bytes(source=source or filename, filename=filename, raw=raw)
    return await ingest_loaded_document(
        session,
        embedder,
        doc,
        force=force,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


async def ingest_directory(
    session: AsyncSession,
    embedder: EmbeddingClient,
    directory: Path,
    force: bool = False,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    extensions: set[str] | None = None,
) -> list[IngestResult]:
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    allowed = extensions or SUPPORTED_EXTENSIONS
    files = sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in allowed
    )
    results: list[IngestResult] = []
    for path in files:
        doc = load_file(path, base_dir=directory)
        res = await ingest_loaded_document(
            session,
            embedder,
            doc,
            force=force,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            commit=False,
        )
        results.append(res)
    # Readers either see the entire previous corpus or the new version.
    await session.commit()
    return results
