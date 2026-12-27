from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    postgres: str
    pgvector_version: str | None
    redis: str
    stale_documents: int
    documents: int
    chunks: int
    embedding_mode: str
    llm_mode: str
    rerank_mode: str


class IngestItemResponse(BaseModel):
    source: str
    status: str
    document_id: str
    chunk_count: int
    embedding_mode: str


class IngestDirRequest(BaseModel):
    directory: str | None = None
    force: bool = False


class IngestDirResponse(BaseModel):
    directory: str
    processed: int
    results: list[IngestItemResponse]


class DocumentSummary(BaseModel):
    id: str
    source: str
    title: str
    file_type: str
    chunk_count: int
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class DeleteDocumentResponse(BaseModel):
    deleted: bool
    document_id: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    source_filter: str | None = None
    mode: str = Field(default="hybrid", pattern="^(hybrid|hybrid_fts|vector|keyword|bm25)$")
    use_rerank: bool = True


class CitationItem(BaseModel):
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


class SearchResponse(BaseModel):
    query: str
    mode: str
    embedding_mode: str
    rerank_mode: str
    results: list[CitationItem]


class QARequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    source_filter: str | None = None
    use_cache: bool = True


class QAResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationItem]
    cache_hit: bool
    embedding_mode: str
    llm_mode: str
    rerank_mode: str
    latency_ms: float
