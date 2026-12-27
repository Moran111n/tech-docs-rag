import re
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from app.retrieval.bm25 import LexicalIndex

from app.config import settings
from app.db.models import Document, DocumentChunk
from app.llm.embeddings import EmbeddingClient

_TS_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+")


def _build_or_tsquery(query: str) -> str:
    """Build a safe OR-joined PostgreSQL tsquery string so multi-term queries still hit."""
    seen: list[str] = []
    for tok in _TS_TOKEN_RE.findall(query.lower()):
        if tok not in seen:
            seen.append(tok)
    return " | ".join(seen[:16])


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    source: str
    title: str
    heading_path: str
    chunk_index: int
    content: str
    rrf_score: float
    similarity: float | None = None
    keyword_score: float | None = None
    vector_rank: int | None = None
    keyword_rank: int | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source": self.source,
            "title": self.title,
            "heading_path": self.heading_path,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "rrf_score": round(self.rrf_score, 6),
            "similarity": round(self.similarity, 4) if self.similarity is not None else None,
            "keyword_score": round(self.keyword_score, 4) if self.keyword_score is not None else None,
            "vector_rank": self.vector_rank,
            "keyword_rank": self.keyword_rank,
            "rerank_score": round(self.rerank_score, 4) if self.rerank_score is not None else None,
        }


async def hybrid_search(
    session: AsyncSession,
    embedder: EmbeddingClient,
    query: str,
    top_k: int | None = None,
    candidate_k: int | None = None,
    rrf_k: int | None = None,
    source_filter: str | None = None,
    mode: str = "hybrid",
    lexical: LexicalIndex | None = None,
) -> list[RetrievedChunk]:
    """RRF with BM25 by default. Keep the original FTS branch for comparisons."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []
    if mode not in {"hybrid", "vector", "keyword", "bm25", "hybrid_fts"}:
        raise ValueError(f"Unsupported search mode '{mode}'")

    final_k = top_k or settings.RETRIEVAL_TOP_K
    cand_k = max(candidate_k or settings.RETRIEVAL_CANDIDATE_K, final_k)
    fusion_k = rrf_k or settings.RRF_K

    vec_rows = []
    if mode in {"hybrid", "vector", "hybrid_fts"}:
        compatible = Document.meta["build"]["embedding"].astext == embedder.signature
        eligible = select(Document.id).where(compatible).limit(1)
        if source_filter:
            eligible = eligible.where(Document.source == source_filter)
        has_vectors = await session.scalar(eligible) is not None
    else:
        has_vectors = False

    if has_vectors:
        query_vector = await embedder.embed_query(cleaned_query)
        # 1) Dense vector branch (pgvector HNSW cosine distance)
        distance_expr = DocumentChunk.embedding.cosine_distance(query_vector)
        vec_stmt = (
            select(
                DocumentChunk,
                Document.source,
                Document.title,
                (1.0 - distance_expr).label("similarity"),
            )
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(compatible)
            .options(defer(DocumentChunk.embedding))
            .order_by(distance_expr.asc())
            .limit(cand_k)
        )
        if source_filter:
            vec_stmt = vec_stmt.where(Document.source == source_filter)
        vec_rows = (await session.execute(vec_stmt)).all()

    # 2) Full-text keyword branch (PostgreSQL GIN index with 'simple' config)
    kw_rows = []
    if mode in {"hybrid", "bm25"}:
        snapshot = await (lexical or LexicalIndex()).snapshot(session)
        scores = snapshot.rank(cleaned_query, cand_k, source_filter)
        if scores:
            stmt = (
                select(DocumentChunk, Document.source, Document.title)
                .join(Document, DocumentChunk.document_id == Document.id)
                .options(defer(DocumentChunk.embedding))
                .where(DocumentChunk.id.in_([cid for cid, _ in scores]))
            )
            found = {row[0].id: row for row in (await session.execute(stmt)).all()}
            kw_rows = [(*found[cid], score) for cid, score in scores if cid in found]
    elif mode in {"hybrid_fts", "keyword"}:
        or_query_str = _build_or_tsquery(cleaned_query)
        if or_query_str:
            ts_query = func.to_tsquery("simple", or_query_str)
            ts_vector = func.to_tsvector("simple", DocumentChunk.content)
            rank_expr = func.ts_rank_cd(ts_vector, ts_query)
            kw_stmt = (
                select(
                    DocumentChunk,
                    Document.source,
                    Document.title,
                    rank_expr.label("kw_score"),
                )
                .join(Document, DocumentChunk.document_id == Document.id)
                .where(ts_vector.op("@@")(ts_query))
                .options(defer(DocumentChunk.embedding))
                .order_by(rank_expr.desc(), Document.source, DocumentChunk.chunk_index)
                .limit(cand_k)
            )
            if source_filter:
                kw_stmt = kw_stmt.where(Document.source == source_filter)
            kw_rows = (await session.execute(kw_stmt)).all()

    # 3) Reciprocal Rank Fusion (RRF)
    merged: dict[str, RetrievedChunk] = {}

    for rank, (chunk, source, title, similarity) in enumerate(vec_rows, start=1):
        cid = str(chunk.id)
        sim_val = float(similarity) if similarity is not None else None
        merged[cid] = RetrievedChunk(
            chunk_id=cid,
            document_id=str(chunk.document_id),
            source=source,
            title=title,
            heading_path=(chunk.meta or {}).get("heading_path", ""),
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            rrf_score=1.0 / (fusion_k + rank),
            similarity=sim_val,
            vector_rank=rank,
        )

    for rank, (chunk, source, title, kw_score) in enumerate(kw_rows, start=1):
        cid = str(chunk.id)
        score_val = float(kw_score) if kw_score is not None else None
        if cid in merged:
            merged[cid].rrf_score += 1.0 / (fusion_k + rank)
            merged[cid].keyword_score = score_val
            merged[cid].keyword_rank = rank
        else:
            merged[cid] = RetrievedChunk(
                chunk_id=cid,
                document_id=str(chunk.document_id),
                source=source,
                title=title,
                heading_path=(chunk.meta or {}).get("heading_path", ""),
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                rrf_score=1.0 / (fusion_k + rank),
                keyword_score=score_val,
                keyword_rank=rank,
            )

    ranked = sorted(
        merged.values(),
        key=lambda item: (item.rrf_score, item.similarity or 0.0),
        reverse=True,
    )
    return ranked[:final_k]
