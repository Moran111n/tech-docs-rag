from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    APP_ENV: str = "development"
    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = 8000
    DATA_DIR: str = "data"

    # PostgreSQL (pgvector)
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "rag"
    POSTGRES_PASSWORD: str = "rag_password"
    POSTGRES_DB: str = "rag_db"
    DATABASE_URL: str = "postgresql+asyncpg://rag:rag_password@localhost:5432/rag_db"

    # Redis
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL_SECONDS: int = 300

    # LLM & Embedding (OpenAI-compatible)
    LLM_API_KEY: str = ""
    LLM_BASE_URL: str = "https://api.openai.com/v1"
    LLM_MODEL: str = "gpt-4o-mini"
    EMBEDDING_API_KEY: str = ""
    EMBEDDING_BASE_URL: str = "https://api.openai.com/v1"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIM: int = 1536
    # When API key is missing/placeholder, fall back to deterministic local mode
    # so the ingestion/retrieval/API pipeline can be tested end-to-end offline.
    ALLOW_LOCAL_FALLBACK: bool = True

    # Chunking & Retrieval
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    RETRIEVAL_TOP_K: int = 5
    RETRIEVAL_CANDIDATE_K: int = 20
    RRF_K: int = 60

    # Optional Reranker (Cohere/Jina/SiliconFlow compatible /rerank API)
    RERANK_ENABLED: bool = False
    RERANK_API_KEY: str = ""
    RERANK_BASE_URL: str = ""
    RERANK_MODEL: str = "BAAI/bge-reranker-v2-m3"

    @staticmethod
    def _is_configured_key(value: str) -> bool:
        cleaned = (value or "").strip()
        if not cleaned:
            return False
        placeholders = {"your_api_key_here", "sk-xxx", "changeme", "none", "null"}
        return cleaned.lower() not in placeholders

    @property
    def llm_enabled(self) -> bool:
        return self._is_configured_key(self.LLM_API_KEY)

    @property
    def embedding_enabled(self) -> bool:
        return self._is_configured_key(self.EMBEDDING_API_KEY)

    @property
    def rerank_enabled(self) -> bool:
        return (
            self.RERANK_ENABLED
            and self._is_configured_key(self.RERANK_API_KEY)
            and bool(self.RERANK_BASE_URL.strip())
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
