import hashlib
import math
import re
from collections.abc import Sequence

from openai import AsyncOpenAI

from app.config import settings

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_./:-]+|[\u4e00-\u9fff]")


def _local_hash_embed(text: str, dim: int) -> list[float]:
    """Deterministic L2-normalized embedding for offline smoke tests.

    Uses word tokens plus character bigrams for CJK sequences so lexical
    overlap produces non-trivial cosine similarity without external calls.
    """
    vec = [0.0] * dim
    lowered = text.lower()
    tokens = _TOKEN_RE.findall(lowered)

    features: list[tuple[str, float]] = [(tok, 1.0) for tok in tokens]
    # Add CJK bigrams for better Chinese phrase matching in fallback mode
    cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", lowered)
    for run in cjk_runs:
        for i in range(len(run) - 1):
            features.append((run[i : i + 2], 1.2))

    if not features:
        return vec

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


class EmbeddingClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        dim: int | None = None,
    ) -> None:
        effective_key = settings.EMBEDDING_API_KEY if api_key is None else api_key
        self.dim = settings.EMBEDDING_DIM if dim is None else dim
        self.model = settings.EMBEDDING_MODEL if model is None else model
        self.base_url = (settings.EMBEDDING_BASE_URL if base_url is None else base_url).strip()
        self.use_remote = settings._is_configured_key(effective_key)
        self._client: AsyncOpenAI | None = None

        if self.use_remote:
            self._client = AsyncOpenAI(
                api_key=effective_key.strip(),
                timeout=60.0,
                base_url=self.base_url or "https://api.openai.com/v1",
            )
        elif not settings.ALLOW_LOCAL_FALLBACK:
            raise RuntimeError(
                "EMBEDDING_API_KEY is not configured and ALLOW_LOCAL_FALLBACK is false."
            )

    @property
    def mode(self) -> str:
        return "openai" if self.use_remote else "local_fallback"

    @property
    def signature(self) -> str:
        # Same dimensions alone do not imply compatible embedding spaces.
        name = f"{self.base_url.rstrip('/')}|{self.model}" if self.use_remote else "hash-v1"
        return hashlib.sha256(f"{self.mode}|{self.dim}|{name}".encode()).hexdigest()

    async def embed_texts(self, texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
        if not texts:
            return []

        if not self.use_remote:
            return [_local_hash_embed(t, self.dim) for t in texts]

        assert self._client is not None
        results: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            resp = await self._client.embeddings.create(
                model=self.model,
                input=batch,
            )
            ordered = sorted(resp.data, key=lambda item: item.index)
            for item in ordered:
                if len(item.embedding) != self.dim:
                    raise ValueError(
                        f"Embedding dimension mismatch: expected {self.dim}, "
                        f"got {len(item.embedding)} from model {self.model}."
                    )
                results.append(item.embedding)
        return results

    async def embed_query(self, query: str) -> list[float]:
        vectors = await self.embed_texts([query])
        return vectors[0]

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
