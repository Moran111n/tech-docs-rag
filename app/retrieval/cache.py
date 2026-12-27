import hashlib
import json
import logging
from typing import Any

from redis.asyncio import Redis, from_url as redis_from_url

from app.config import settings

logger = logging.getLogger(__name__)


class QACache:
    def __init__(self, redis_url: str | None = None, ttl_seconds: int | None = None,
                 namespace: str = "rag") -> None:
        self._namespace = namespace
        self._version_key = f"{namespace}:kb_version"
        self._url = redis_url or settings.REDIS_URL
        self._ttl = ttl_seconds or settings.CACHE_TTL_SECONDS
        self._redis: Redis = redis_from_url(self._url, decode_responses=True)

    async def ping(self) -> bool:
        try:
            return bool(await self._redis.ping())
        except Exception as exc:  # pragma: no cover - defensive runtime fallback
            logger.warning("Redis ping failed: %s", exc)
            return False

    async def _get_version(self) -> str:
        val = await self._redis.get(self._version_key)
        return val or "0"

    async def bump_version(self) -> None:
        """Invalidate all cached QA results in O(1) when knowledge base changes."""
        try:
            await self._redis.incr(self._version_key)
        except Exception as exc:
            logger.warning("Redis bump_version failed: %s", exc)

    async def snapshot_key(
        self,
        question: str,
        top_k: int,
        mode: str,
        source_filter: str | None,
    ) -> str | None:
        try:
            version = await self._get_version()
        except Exception as exc:
            logger.warning("Redis version unavailable: %s", exc)
            return None
        payload = json.dumps(
            {
                "q": " ".join(question.lower().split()),
                "k": top_k,
                "m": mode,
                "s": source_filter or "",
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
        return f"{self._namespace}:qa:v{version}:{digest}"

    async def get(self, key: str) -> dict[str, Any] | None:
        try:
            raw = await self._redis.get(key)
            return json.loads(raw) if raw else None
        except Exception as exc:
            logger.warning("Redis cache get failed: %s", exc)
            return None

    async def set(self, key: str, value: dict[str, Any]) -> None:
        # Always write to the exact namespace/version captured before retrieval.
        try:
            await self._redis.set(key, json.dumps(value, ensure_ascii=False), ex=self._ttl)
        except Exception as exc:
            logger.warning("Redis cache set failed: %s", exc)

    async def aclose(self) -> None:
        await self._redis.aclose()
