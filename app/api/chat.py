import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db

router = APIRouter(prefix="/api/chat", tags=["chat"])


class ChatStreamRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    source_filter: str | None = None


def _format_sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/stream")
async def chat_stream(
    request: Request,
    body: ChatStreamRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Backwards-compatible SSE format, using the same retriever as /api/v1/qa."""
    rag = request.app.state.rag
    embedder = rag.embedder
    llm = rag.llm
    chunks = await rag.search(
        session=db, query=body.question, top_k=body.top_k, source_filter=body.source_filter
    )
    contexts = [c.to_dict() for c in chunks]

    async def event_generator() -> AsyncIterator[str]:
        # LLMClient.stream_answer() injects SYSTEM_PROMPT and build_user_prompt(question, contexts)
        yield _format_sse(
            "sources",
            {
                "question": body.question,
                "top_k": body.top_k,
                "embedding_mode": embedder.mode,
                "llm_mode": llm.mode,
                "sources": [
                    {
                        "index": idx,
                        "source": item["source"],
                        "heading_path": item["heading_path"],
                        "similarity": item["similarity"],
                        "content": item["content"],
                        "content_preview": item["content"][:120],
                    }
                    for idx, item in enumerate(contexts, start=1)
                ],
            },
        )
        async for delta in llm.stream_answer(body.question, contexts):
            yield _format_sse("delta", {"text": delta})
        yield _format_sse("done", {"status": "ok"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
