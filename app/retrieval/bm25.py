"""Process-local inverted index for small corpora, refreshed by document revision."""
import asyncio
import heapq
import math
from collections import Counter, defaultdict
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentChunk
from app.tokenizer import tokens


class BM25:
    def __init__(self, rows, k1: float = 1.2, b: float = 0.75):
        self.rows = [(cid, source) for cid, source, _ in rows]
        self.postings = defaultdict(list)
        counts = [Counter(tokens(content)) for _, _, content in rows]
        n = len(counts)
        avg_len = sum(c.total() for c in counts) / max(n, 1) or 1
        df = Counter(term for c in counts for term in c)
        for i, c in enumerate(counts):
            norm = k1 * (1 - b + b * c.total() / avg_len)
            for term, freq in c.items():
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                self.postings[term].append((i, idf * (k1 + 1) * freq / (freq + norm)))

    def rank(self, query: str, k: int, source: str | None = None) -> list[tuple[UUID, float]]:
        scores = defaultdict(float)
        for term in sorted(set(tokens(query))):
            for i, score in self.postings.get(term, ()):
                if not source or self.rows[i][1] == source:
                    scores[i] += score
        order = heapq.nsmallest(k, scores, key=lambda i: (-scores[i], i))
        return [(self.rows[i][0], scores[i]) for i in order]


class LexicalIndex:
    def __init__(self):
        self._lock = asyncio.Lock()
        self._revision = None
        self._index = BM25([])

    async def snapshot(self, session: AsyncSession) -> BM25:
        revisions = select(
            Document.id, Document.updated_at, Document.meta["revision"].astext
        ).order_by(Document.id)
        version = tuple((await session.execute(revisions)).all())
        if self._revision == version:
            return self._index
        async with self._lock:
            if self._revision != version:
                stmt = select(
                    DocumentChunk.id, DocumentChunk.source, DocumentChunk.content
                ).order_by(DocumentChunk.source, DocumentChunk.chunk_index)
                rows = (await session.execute(stmt)).all()
                self._index = await asyncio.to_thread(BM25, rows)
                self._revision = version
            return self._index
