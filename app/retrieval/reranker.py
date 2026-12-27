import logging

import httpx

from app.config import settings
from app.retrieval.hybrid import RetrievedChunk

logger = logging.getLogger(__name__)


class RerankerClient:
    """Pluggable reranker supporting Cohere/Jina/SiliconFlow-style /rerank endpoints.

    Gracefully falls back to the input RRF ranking when disabled or on remote errors.
    """

    def __init__(
        self,
        enabled: bool | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        eff_enabled = settings.RERANK_ENABLED if enabled is None else enabled
        eff_key = settings.RERANK_API_KEY if api_key is None else api_key
        eff_url = (settings.RERANK_BASE_URL if base_url is None else base_url).strip().rstrip("/")
        eff_model = settings.RERANK_MODEL if model is None else model

        self.use_remote = (
            eff_enabled
            and settings._is_configured_key(eff_key)
            and bool(eff_url)
        )
        self.model = eff_model
        self.base_url = eff_url
        self._api_key = eff_key.strip()
        self._client: httpx.AsyncClient | None = (
            httpx.AsyncClient(timeout=20.0) if self.use_remote else None
        )

    @property
    def mode(self) -> str:
        return "remote" if self.use_remote else "disabled"

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates or not self.use_remote or self._client is None:
            return candidates[:top_k]

        url = self.base_url if self.base_url.endswith("/rerank") else f"{self.base_url}/rerank"
        payload = {
            "model": self.model,
            "query": query,
            "documents": [c.content for c in candidates],
            "top_n": min(top_k, len(candidates)),
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        try:
            resp = await self._client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            items = data.get("results") or []
            scored = []
            seen = set()
            for item in items:
                idx = int(item["index"])
                if 0 <= idx < len(candidates) and idx not in seen:
                    seen.add(idx)
                    scored.append((idx, float(item["relevance_score"])))
            if len(scored) >= min(top_k, len(candidates)):
                for idx, score in scored[:top_k]:
                    candidates[idx].rerank_score = score
                return [candidates[idx] for idx, _ in scored[:top_k]]
        except Exception as exc:
            logger.warning("Rerank request failed; falling back to RRF ranking: %s", exc)

        return candidates[:top_k]

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
