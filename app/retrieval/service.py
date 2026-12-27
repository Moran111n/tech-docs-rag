import json
import time
from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.llm.client import LLMClient
from app.llm.embeddings import EmbeddingClient
from app.retrieval.bm25 import LexicalIndex
from app.retrieval.cache import QACache
from app.retrieval.hybrid import RetrievedChunk, hybrid_search
from app.retrieval.reranker import RerankerClient


class RAGService:
    def __init__(
        self,
        embedder: EmbeddingClient,
        llm: LLMClient,
        cache: QACache,
        reranker: RerankerClient | None = None,
    ) -> None:
        self.lexical = LexicalIndex()
        self.embedder = embedder
        self.llm = llm
        self.cache = cache
        self.reranker = reranker or RerankerClient()

    @property
    def mode_signature(self) -> str:
        return json.dumps([
            "bm25-v1", self.embedder.signature, self.llm.mode, self.llm.model,
            self.llm.base_url, self.reranker.mode, self.reranker.model, self.reranker.base_url,
            settings.RETRIEVAL_CANDIDATE_K, settings.RRF_K,
        ])

    def rerank_status(self, chunks: list[RetrievedChunk], enabled: bool = True) -> str:
        if not enabled or not self.reranker.use_remote:
            return "disabled"
        if not chunks:
            return "skipped"
        return "remote" if any(c.rerank_score is not None for c in chunks) else "fallback"

    async def search(
        self,
        session: AsyncSession,
        query: str,
        top_k: int | None = None,
        source_filter: str | None = None,
        mode: str = "hybrid",
        use_rerank: bool = True,
    ) -> list[RetrievedChunk]:
        final_k = top_k or settings.RETRIEVAL_TOP_K
        recall_k = (
            max(settings.RETRIEVAL_CANDIDATE_K, final_k * 2)
            if (use_rerank and self.reranker.use_remote)
            else final_k
        )
        candidates = await hybrid_search(
            session=session,
            embedder=self.embedder,
            query=query,
            top_k=recall_k,
            source_filter=source_filter,
            mode=mode,
            lexical=self.lexical,
        )
        if use_rerank and self.reranker.use_remote:
            return await self.reranker.rerank(query=query, candidates=candidates, top_k=final_k)
        return candidates[:final_k]

    async def answer(
        self,
        session: AsyncSession,
        question: str,
        top_k: int | None = None,
        source_filter: str | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        effective_k = top_k or settings.RETRIEVAL_TOP_K

        key = None
        if use_cache:
            key = await self.cache.snapshot_key(
                question=question,
                top_k=effective_k,
                mode=self.mode_signature,
                source_filter=source_filter,
            )
            cached = await self.cache.get(key) if key else None
            if cached is not None:
                cached["question"] = question
                cached["cache_hit"] = True
                cached["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
                return cached

        chunks = await self.search(
            session=session,
            query=question,
            top_k=effective_k,
            source_filter=source_filter,
        )
        citations = [c.to_dict() for c in chunks]
        answer_text = await self.llm.generate_answer(question, citations)

        result = {
            "question": question,
            "answer": answer_text,
            "citations": citations,
            "cache_hit": False,
            "embedding_mode": self.embedder.mode,
            "llm_mode": self.llm.mode,
            "rerank_mode": self.rerank_status(chunks),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }

        if key and result["rerank_mode"] != "fallback":
            await self.cache.set(key, result)

        return result

    async def stream_answer(
        self,
        session: AsyncSession,
        question: str,
        top_k: int | None = None,
        source_filter: str | None = None,
    ) -> AsyncIterator[str]:
        effective_k = top_k or settings.RETRIEVAL_TOP_K
        chunks = await self.search(
            session=session,
            query=question,
            top_k=effective_k,
            source_filter=source_filter,
        )
        citations = [c.to_dict() for c in chunks]

        yield _sse_event(
            "citations",
            {
                "citations": citations,
                "embedding_mode": self.embedder.mode,
                "llm_mode": self.llm.mode,
                "rerank_mode": self.rerank_status(chunks),
            },
        )
        async for token in self.llm.stream_answer(question, citations):
            yield _sse_event("delta", {"text": token})
        yield _sse_event("done", {"status": "ok"})


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
