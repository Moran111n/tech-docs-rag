from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from app.config import settings
from app.llm.prompts import SYSTEM_PROMPT, build_user_prompt
from app.tokenizer import tokens

NO_ANSWER = "当前文档库中未找到足够信息。"


def _build_local_answer(question: str, contexts: list[dict]) -> str:
    # A lexical fallback cannot infer answers from weak matches.
    terms = set(tokens(question))
    if not terms or not any(
        len(terms.intersection(tokens(item["content"]))) >= min(2, len(terms))
        for item in contexts
    ):
        return "[local_fallback] " + NO_ANSWER

    lines = [
        "[local_fallback] 当前未配置 LLM_API_KEY，以下为基于检索结果的摘录汇总：",
        "",
    ]
    for idx, item in enumerate(contexts[:3], start=1):
        snippet = item.get("content", "").strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:220].rstrip() + "..."
        lines.append(f"- [{idx}] {snippet}")

    lines.extend(
        [
            "",
            f"问题：{question}",
            "（在 .env 中填入真实的 LLM_API_KEY / EMBEDDING_API_KEY 后即可生成大模型总结回答。）",
        ]
    )
    return "\n".join(lines)


class LLMClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        effective_key = settings.LLM_API_KEY if api_key is None else api_key
        self.model = settings.LLM_MODEL if model is None else model
        self.base_url = (settings.LLM_BASE_URL if base_url is None else base_url).strip()
        self.use_remote = settings._is_configured_key(effective_key)
        self._client: AsyncOpenAI | None = None

        if self.use_remote:
            self._client = AsyncOpenAI(
                api_key=effective_key.strip(),
                timeout=90.0,
                base_url=self.base_url or "https://api.openai.com/v1",
            )
        elif not settings.ALLOW_LOCAL_FALLBACK:
            raise RuntimeError(
                "LLM_API_KEY is not configured and ALLOW_LOCAL_FALLBACK is false."
            )

    @property
    def mode(self) -> str:
        return "openai" if self.use_remote else "local_fallback"

    async def generate_answer(self, question: str, contexts: list[dict]) -> str:
        if not contexts:
            return NO_ANSWER
        if not self.use_remote:
            return _build_local_answer(question, contexts)

        assert self._client is not None
        user_prompt = build_user_prompt(question, contexts)
        resp = await self._client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    async def stream_answer(self, question: str, contexts: list[dict]) -> AsyncIterator[str]:
        if not contexts:
            yield NO_ANSWER
            return
        if not self.use_remote:
            answer = _build_local_answer(question, contexts)
            step = 24
            for i in range(0, len(answer), step):
                yield answer[i : i + step]
            return

        assert self._client is not None
        user_prompt = build_user_prompt(question, contexts)
        stream = await self._client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            stream=True,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
