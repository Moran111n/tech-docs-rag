"""Compatibility entry point. Share vector eligibility checks with hybrid retrieval."""
from sqlalchemy.ext.asyncio import AsyncSession

from app.llm.embeddings import EmbeddingClient
from app.retrieval.hybrid import RetrievedChunk, hybrid_search


async def vector_search_top_k(
    session: AsyncSession,
    embedder: EmbeddingClient,
    query: str,
    top_k: int = 5,
    source_filter: str | None = None,
) -> list[RetrievedChunk]:
    return await hybrid_search(
        session, embedder, query, top_k=top_k, source_filter=source_filter, mode="vector",
    )
