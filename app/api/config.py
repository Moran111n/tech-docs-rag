from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app.config import settings
from app.llm.client import LLMClient
from app.llm.embeddings import EmbeddingClient
from app.retrieval.reranker import RerankerClient

router = APIRouter(prefix="/api/v1/config", tags=["config"])

_ENV_PATH = Path(".env")


class ModelConfigStatus(BaseModel):
    llm_configured: bool
    llm_mode: str
    llm_base_url: str
    llm_model: str
    embedding_configured: bool
    embedding_mode: str
    embedding_base_url: str
    embedding_model: str
    embedding_dim: int
    rerank_enabled: bool
    rerank_configured: bool
    rerank_mode: str
    rerank_base_url: str
    rerank_model: str


class ModelConfigUpdateRequest(BaseModel):
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    embedding_api_key: str | None = None
    embedding_base_url: str | None = None
    embedding_model: str | None = None
    embedding_dim: int | None = None
    rerank_enabled: bool | None = None
    rerank_api_key: str | None = None
    rerank_base_url: str | None = None
    rerank_model: str | None = None
    save_to_env: bool = True


def _update_env_file(updates: dict[str, str]) -> None:
    lines: list[str] = []
    if _ENV_PATH.exists():
        lines = _ENV_PATH.read_text(encoding="utf-8").splitlines()

    remaining = dict(updates)
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in remaining:
            new_lines.append(f"{key}={remaining.pop(key)}")
        else:
            new_lines.append(line)

    if remaining:
        if new_lines and new_lines[-1].strip():
            new_lines.append("")
        for key, value in remaining.items():
            new_lines.append(f"{key}={value}")

    _ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _build_status(request: Request) -> ModelConfigStatus:
    rag = request.app.state.rag
    return ModelConfigStatus(
        llm_configured=rag.llm.use_remote,
        llm_mode=rag.llm.mode,
        llm_base_url=rag.llm.base_url,
        llm_model=rag.llm.model,
        embedding_configured=rag.embedder.use_remote,
        embedding_mode=rag.embedder.mode,
        embedding_base_url=rag.embedder.base_url,
        embedding_model=rag.embedder.model,
        embedding_dim=rag.embedder.dim,
        rerank_enabled=settings.RERANK_ENABLED,
        rerank_configured=rag.reranker.use_remote,
        rerank_mode=rag.reranker.mode,
        rerank_base_url=rag.reranker.base_url,
        rerank_model=rag.reranker.model,
    )


@router.get("/models", response_model=ModelConfigStatus)
async def get_model_config(request: Request) -> ModelConfigStatus:
    """Return current model/API configuration status without exposing secret keys."""
    return _build_status(request)


@router.post("/models", response_model=ModelConfigStatus)
async def update_model_config(
    request: Request,
    body: ModelConfigUpdateRequest,
) -> ModelConfigStatus:
    """Hot-reload LLM, Embedding, and Reranker clients; optionally persist to .env."""
    if body.embedding_dim is not None and body.embedding_dim != settings.EMBEDDING_DIM:
        raise HTTPException(status_code=409, detail="向量维度变更需迁移数据库并重建索引。")
    for field in ("llm", "embedding", "rerank"):
        url = getattr(body, f"{field}_base_url") or ""
        key = getattr(body, f"{field}_api_key") or ""
        previous = getattr(settings, f"{field.upper()}_BASE_URL")
        previous_key = getattr(settings, f"{field.upper()}_API_KEY")
        if (url.strip() and url.strip().rstrip("/") != previous.strip().rstrip("/")
                and settings._is_configured_key(previous_key) and not key.strip()):
            raise HTTPException(status_code=400, detail=f"更换 {field} 服务地址时请重新填写对应的密钥。")
    if any(isinstance(v, str) and ("\n" in v or "\r" in v) for v in body.model_dump().values()):
        raise HTTPException(status_code=400, detail="配置字段必须是单行文本。")
    env_updates: dict[str, str] = {}

    if body.llm_api_key is not None and body.llm_api_key.strip():
        settings.LLM_API_KEY = body.llm_api_key.strip()
        env_updates["LLM_API_KEY"] = settings.LLM_API_KEY
    if body.llm_base_url is not None and body.llm_base_url.strip():
        settings.LLM_BASE_URL = body.llm_base_url.strip()
        env_updates["LLM_BASE_URL"] = settings.LLM_BASE_URL
    if body.llm_model is not None and body.llm_model.strip():
        settings.LLM_MODEL = body.llm_model.strip()
        env_updates["LLM_MODEL"] = settings.LLM_MODEL

    if body.embedding_api_key is not None and body.embedding_api_key.strip():
        settings.EMBEDDING_API_KEY = body.embedding_api_key.strip()
        env_updates["EMBEDDING_API_KEY"] = settings.EMBEDDING_API_KEY
    if body.embedding_base_url is not None and body.embedding_base_url.strip():
        settings.EMBEDDING_BASE_URL = body.embedding_base_url.strip()
        env_updates["EMBEDDING_BASE_URL"] = settings.EMBEDDING_BASE_URL
    if body.embedding_model is not None and body.embedding_model.strip():
        settings.EMBEDDING_MODEL = body.embedding_model.strip()
        env_updates["EMBEDDING_MODEL"] = settings.EMBEDDING_MODEL

    if body.rerank_enabled is not None:
        settings.RERANK_ENABLED = body.rerank_enabled
        env_updates["RERANK_ENABLED"] = "true" if body.rerank_enabled else "false"
    if body.rerank_api_key is not None and body.rerank_api_key.strip():
        settings.RERANK_API_KEY = body.rerank_api_key.strip()
        env_updates["RERANK_API_KEY"] = settings.RERANK_API_KEY
    if body.rerank_base_url is not None and body.rerank_base_url.strip():
        settings.RERANK_BASE_URL = body.rerank_base_url.strip()
        env_updates["RERANK_BASE_URL"] = settings.RERANK_BASE_URL
    if body.rerank_model is not None and body.rerank_model.strip():
        settings.RERANK_MODEL = body.rerank_model.strip()
        env_updates["RERANK_MODEL"] = settings.RERANK_MODEL

    if body.save_to_env and env_updates:
        _update_env_file(env_updates)

    # Hot-swap runtime clients cleanly
    old_embedder = request.app.state.embedder
    old_llm = request.app.state.llm
    old_reranker = request.app.state.reranker

    new_embedder = EmbeddingClient()
    new_llm = LLMClient()
    new_reranker = RerankerClient()

    request.app.state.embedder = new_embedder
    request.app.state.llm = new_llm
    request.app.state.reranker = new_reranker
    request.app.state.rag.embedder = new_embedder
    request.app.state.rag.llm = new_llm
    request.app.state.rag.reranker = new_reranker

    await request.app.state.rag.cache.bump_version()
    await old_embedder.aclose()
    await old_llm.aclose()
    await old_reranker.aclose()

    return _build_status(request)


class ListModelsRequest(BaseModel):
    target: str = "llm"  # "llm" | "embedding" | "rerank"
    base_url: str | None = None
    api_key: str | None = None


@router.post("/list-models")
async def list_remote_models(body: ListModelsRequest) -> dict:
    """Fetch available model IDs from an OpenAI-compatible GET /models endpoint."""
    if body.target == "embedding":
        fallback_url = settings.EMBEDDING_BASE_URL
        fallback_key = settings.EMBEDDING_API_KEY
    elif body.target == "rerank":
        fallback_url = settings.RERANK_BASE_URL or settings.EMBEDDING_BASE_URL
        fallback_key = settings.RERANK_API_KEY or settings.EMBEDDING_API_KEY
    else:
        fallback_url = settings.LLM_BASE_URL
        fallback_key = settings.LLM_API_KEY

    base_url = (body.base_url or fallback_url or "").strip().rstrip("/")
    same_service = base_url == (fallback_url or "").strip().rstrip("/")
    api_key = (body.api_key or (fallback_key if same_service else "")).strip()

    if not base_url:
        raise HTTPException(status_code=400, detail="请先填写 Base URL。")

    url = base_url if base_url.endswith("/models") else f"{base_url}/models"
    headers = {"Authorization": f"Bearer {api_key}"} if settings._is_configured_key(api_key) else {}

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"拉取模型列表失败：{exc}") from exc

    raw_items = data.get("data") if isinstance(data, dict) else data
    models = sorted(
        {
            str(item["id"])
            for item in (raw_items or [])
            if isinstance(item, dict) and item.get("id")
        }
    )
    return {"base_url": base_url, "count": len(models), "models": models}
