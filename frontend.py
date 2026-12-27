"""Single-file Streamlit frontend for the local Tech Docs RAG API.

Usage:
    streamlit run frontend.py
"""

import json
from pathlib import Path
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

import httpx
import streamlit as st

DEFAULT_BACKEND_ORIGIN = "http://127.0.0.1:8000"
CUSTOM_OPTION = "自定义输入..."

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "自定义": {
        "llm_base_url": "",
        "emb_base_url": "",
        "rerank_base_url": "",
        "llm_models": [
            "gpt-4o-mini",
            "gpt-4o",
            "deepseek-chat",
            "Qwen/Qwen2.5-72B-Instruct",
        ],
        "emb_models": [
            "text-embedding-3-small",
            "text-embedding-3-large",
            "BAAI/bge-m3",
            "BAAI/bge-large-zh-v1.5",
        ],
        "rerank_models": [
            "BAAI/bge-reranker-v2-m3",
            "Qwen/Qwen3-Reranker-0.6B",
            "jina-reranker-v2-base-multilingual",
        ],
    },
    "SiliconFlow 硅基流动": {
        "llm_base_url": "https://api.siliconflow.cn/v1",
        "emb_base_url": "https://api.siliconflow.cn/v1",
        "rerank_base_url": "https://api.siliconflow.cn/v1",
        "llm_models": [
            "deepseek-ai/DeepSeek-V3",
            "deepseek-ai/DeepSeek-R1",
            "Qwen/Qwen2.5-72B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
        ],
        "emb_models": [
            "BAAI/bge-m3",
            "BAAI/bge-large-zh-v1.5",
            "Qwen/Qwen3-Embedding-0.6B",
        ],
        "rerank_models": [
            "BAAI/bge-reranker-v2-m3",
            "BAAI/bge-reranker-v2-m3-base",
            "Qwen/Qwen3-Reranker-0.6B",
        ],
    },
    "OpenAI 官方": {
        "llm_base_url": "https://api.openai.com/v1",
        "emb_base_url": "https://api.openai.com/v1",
        "rerank_base_url": "https://api.siliconflow.cn/v1",
        "llm_models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"],
        "emb_models": ["text-embedding-3-small", "text-embedding-3-large"],
        "rerank_models": ["BAAI/bge-reranker-v2-m3", "rerank-v3.5"],
    },
    "DeepSeek": {
        "llm_base_url": "https://api.deepseek.com/v1",
        "emb_base_url": "https://api.siliconflow.cn/v1",
        "rerank_base_url": "https://api.siliconflow.cn/v1",
        "llm_models": ["deepseek-chat", "deepseek-reasoner"],
        "emb_models": ["BAAI/bge-m3", "text-embedding-3-small"],
        "rerank_models": ["BAAI/bge-reranker-v2-m3"],
    },
    "智谱 GLM": {
        "llm_base_url": "https://open.bigmodel.cn/api/paas/v4",
        "emb_base_url": "https://open.bigmodel.cn/api/paas/v4",
        "rerank_base_url": "https://open.bigmodel.cn/api/paas/v4",
        "llm_models": ["glm-4-flash", "glm-4-plus", "glm-4-air"],
        "emb_models": ["embedding-3", "embedding-2"],
        "rerank_models": ["rerank"],
    },
    "Ollama 本地": {
        "llm_base_url": "http://127.0.0.1:11434/v1",
        "emb_base_url": "http://127.0.0.1:11434/v1",
        "rerank_base_url": "http://127.0.0.1:11434/v1",
        "llm_models": ["qwen2.5:7b", "llama3.1:8b", "deepseek-r1:7b"],
        "emb_models": ["bge-m3", "nomic-embed-text"],
        "rerank_models": ["bge-reranker-v2-m3"],
    },
}

st.set_page_config(
    page_title="Tech Docs RAG 问答",
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="expanded",
)


def normalize_origin(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return DEFAULT_BACKEND_ORIGIN


def fetch_model_config(origin: str) -> dict[str, Any] | None:
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{origin}/api/v1/config/models")
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPError:
        return None


def update_model_config(origin: str, payload: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(timeout=15.0) as client:
        resp = client.post(f"{origin}/api/v1/config/models", json=payload)
        resp.raise_for_status()
        return resp.json()


def fetch_remote_models(
    origin: str,
    target: str,
    base_url: str,
    api_key: str,
) -> list[str]:
    payload: dict[str, Any] = {"target": target, "base_url": base_url}
    if api_key.strip():
        payload["api_key"] = api_key.strip()
    with httpx.Client(timeout=15.0) as client:
        resp = client.post(f"{origin}/api/v1/config/list-models", json=payload)
        resp.raise_for_status()
        return resp.json().get("models") or []


def rebuild_vectors(origin: str) -> dict[str, Any]:
    with httpx.Client(timeout=300.0) as client:
        resp = client.post(f"{origin}/api/v1/documents/ingest-dir", json={"force": True})
        resp.raise_for_status()
        return resp.json()


def select_or_custom_model(
    label: str,
    options: list[str],
    current_value: str,
    key_prefix: str,
) -> str:
    merged: list[str] = []
    for item in [current_value, *options]:
        val = (item or "").strip()
        if val and val not in merged:
            merged.append(val)
    merged.append(CUSTOM_OPTION)

    default_idx = merged.index(current_value) if current_value in merged else 0
    choice = st.selectbox(label, options=merged, index=default_idx, key=f"{key_prefix}_sel")
    if choice == CUSTOM_OPTION:
        return st.text_input(
            f"{label}（自定义）",
            value=current_value,
            key=f"{key_prefix}_custom",
        ).strip()
    return choice


def iter_sse_events(
    api_url: str,
    question: str,
    top_k: int,
    source_filter: str | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Send a POST request to /api/v1/qa/stream and yield parsed (event, data) tuples."""
    payload: dict[str, Any] = {"question": question, "top_k": top_k}
    if source_filter:
        payload["source_filter"] = source_filter

    with httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        with client.stream(
            "POST",
            api_url,
            json=payload,
            headers={"Accept": "text/event-stream"},
        ) as response:
            response.raise_for_status()
            event_name = "message"
            data_lines: list[str] = []

            for raw_line in response.iter_lines():
                line = raw_line.strip("\r")
                if not line:
                    if data_lines:
                        raw_data = "\n".join(data_lines)
                        try:
                            parsed = json.loads(raw_data)
                        except json.JSONDecodeError:
                            parsed = {"raw": raw_data}
                        yield event_name, parsed
                        event_name = "message"
                        data_lines = []
                    continue

                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event_name = line[len("event:") :].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[len("data:") :].strip())

            if data_lines:
                raw_data = "\n".join(data_lines)
                try:
                    parsed = json.loads(raw_data)
                except json.JSONDecodeError:
                    parsed = {"raw": raw_data}
                yield event_name, parsed


def request_qa(
    api_url: str,
    question: str,
    top_k: int,
    source_filter: str | None = None,
) -> dict[str, Any]:
    """Call the non-streaming /api/v1/qa endpoint and return JSON response."""
    payload: dict[str, Any] = {"question": question, "top_k": top_k}
    if source_filter:
        payload["source_filter"] = source_filter

    with httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        response = client.post(api_url, json=payload)
        response.raise_for_status()
        return response.json()


def render_sources(sources: list[dict[str, Any]], meta: dict[str, Any] | None = None) -> None:
    if not sources:
        return

    label = f"📎 本次检索到的 Top-{len(sources)} 原文片段与来源"
    with st.expander(label, expanded=False):
        if meta:
            parts = [
                f"Embedding：`{meta.get('embedding_mode', 'unknown')}`",
                f"LLM：`{meta.get('llm_mode', 'unknown')}`",
            ]
            parts.append(f"精排：`{meta.get('rerank_mode', 'unknown')}`")
            if "stream" in meta:
                parts.append(f"流式：`{'开' if meta['stream'] else '关'}`")
            if meta.get("cache_hit") is not None:
                parts.append(f"缓存：`{'命中' if meta['cache_hit'] else '未命中'}`")
            if meta.get("latency_ms") is not None:
                parts.append(f"耗时：`{meta['latency_ms']} ms`")
            st.caption(" ｜ ".join(parts))

        for item in sources:
            idx = item.get("index", "?")
            filename = item.get("source", "unknown")
            heading = item.get("heading_path") or ""
            sim = item.get("similarity")
            sim_text = f" ｜ 相似度 `{sim:.4f}`" if isinstance(sim, (int, float)) else ""

            header = f"**[{idx}] `{filename}`**{sim_text}"
            if item.get("vector_rank"):
                header += f" ｜ 向量排名 {item['vector_rank']}"
            if item.get("keyword_rank"):
                header += f" ｜ BM25 排名 {item['keyword_rank']}"
            if heading:
                header += f"\n\n章节：{heading}"
            st.markdown(header)

            snippet = item.get("content") or item.get("content_preview") or ""
            st.text(snippet)
            st.divider()


# --- Sidebar ---
with st.sidebar:
    page = st.radio("工作区", ["文档问答", "检索对比", "评测报告"], horizontal=True)
    st.divider()
    st.subheader("查询设置")
    use_stream = st.toggle(
        "启用流式传输 (SSE)",
        value=True,
        help="开启：调用 /api/v1/qa/stream 打字机流式输出；关闭：调用 /api/v1/qa 一次性返回（支持 Redis 缓存）",
    )
    backend_origin = normalize_origin(
        st.text_input("后端服务地址", value=DEFAULT_BACKEND_ORIGIN)
    )
    stream_api_url = f"{backend_origin}/api/v1/qa/stream"
    qa_api_url = f"{backend_origin}/api/v1/qa"

    top_k = st.slider("检索 Top-K 数量", min_value=1, max_value=10, value=5)
    source_filter = st.text_input("限定来源文件名（可选）", placeholder="例如 cors.md").strip() or None

    st.divider()
    current_cfg = fetch_model_config(backend_origin)
    with st.expander("🔑 模型与 API 配置", expanded=False):
        if current_cfg is None:
            st.warning("暂未连上后端配置接口，请确认服务已启动。")
        else:
            st.caption(
                f"LLM：`{current_cfg['llm_mode']}` ｜ "
                f"Emb：`{current_cfg['embedding_mode']}` ｜ "
                f"Rerank：`{current_cfg['rerank_mode']}`"
            )

            preset_name = st.selectbox(
                "服务商预设",
                options=list(PROVIDER_PRESETS.keys()),
                index=0,
                help="选择预设会自动填充推荐 Base URL 与常用模型列表；也可自行修改或自定义输入。",
            )
            preset = PROVIDER_PRESETS[preset_name]
            remote_models = st.session_state.get("fetched_models", [])

            st.markdown("**对话模型 (LLM)**")
            llm_api_key = st.text_input(
                "LLM API Key",
                type="password",
                placeholder="留空则保留当前配置",
                key="cfg_llm_key",
            )
            default_llm_url = preset["llm_base_url"] or current_cfg.get(
                "llm_base_url", "https://api.openai.com/v1"
            )
            llm_base_url = st.text_input(
                "LLM Base URL",
                value=default_llm_url,
                key=f"cfg_llm_url_{preset_name}",
            )
            if st.button("🔍 拉取该服务商可用模型列表", width="stretch"):
                try:
                    fetched = fetch_remote_models(
                        backend_origin,
                        target="llm",
                        base_url=llm_base_url,
                        api_key=llm_api_key,
                    )
                    st.session_state["fetched_models"] = fetched
                    remote_models = fetched
                    st.success(f"已拉取到 {len(fetched)} 个模型，可在下方下拉框选择！")
                except httpx.HTTPError as exc:
                    st.error(f"拉取失败：{exc}")

            llm_options = list(dict.fromkeys([*remote_models, *preset["llm_models"]]))
            llm_model = select_or_custom_model(
                "LLM Model",
                llm_options,
                current_cfg.get("llm_model", "gpt-4o-mini"),
                key_prefix=f"llm_{preset_name}",
            )

            st.divider()
            st.markdown("**向量模型 (Embedding)**")
            emb_reuse_llm = st.checkbox("复用 LLM 的 API Key 和 Base URL", value=False)
            if emb_reuse_llm:
                emb_api_key = llm_api_key
                emb_base_url = llm_base_url
                st.caption(f"将复用：`{emb_base_url}`")
            else:
                emb_api_key = st.text_input(
                    "Embedding API Key",
                    type="password",
                    placeholder="留空则保留当前配置",
                    key="cfg_emb_key",
                )
                default_emb_url = preset["emb_base_url"] or current_cfg.get(
                    "embedding_base_url", "https://api.openai.com/v1"
                )
                emb_base_url = st.text_input(
                    "Embedding Base URL",
                    value=default_emb_url,
                    key=f"cfg_emb_url_{preset_name}",
                )

            emb_options = list(
                dict.fromkeys(
                    [
                        *(m for m in remote_models if "embed" in m.lower() or "bge" in m.lower()),
                        *preset["emb_models"],
                    ]
                )
            )
            emb_model = select_or_custom_model(
                "Embedding Model",
                emb_options,
                current_cfg.get("embedding_model", "text-embedding-3-small"),
                key_prefix=f"emb_{preset_name}",
            )
            st.caption(
                f"当前库向量维度：`{current_cfg.get('embedding_dim', 1536)}`（所选 Embedding 输出维度需一致）"
            )

            st.divider()
            st.markdown("**重排模型 (Rerank，可选)**")
            rerank_enabled = st.checkbox(
                "启用 Reranker",
                value=bool(current_cfg.get("rerank_enabled", False)),
            )
            rerank_reuse_emb = st.checkbox(
                "复用 Embedding 的 API Key 和 Base URL",
                value=False,
                help="同一平台（如硅基流动/智谱）Key 和 Base URL 可以一致，但模型名必须分别选。",
            )
            if rerank_reuse_emb:
                rerank_api_key = emb_api_key
                rerank_base_url = emb_base_url
                st.caption(f"将复用：`{rerank_base_url}`")
            else:
                rerank_api_key = st.text_input(
                    "Rerank API Key",
                    type="password",
                    placeholder="留空则保留当前配置",
                    key="cfg_rr_key",
                )
                default_rr_url = preset["rerank_base_url"] or (
                    current_cfg.get("rerank_base_url") or "https://api.siliconflow.cn/v1"
                )
                rerank_base_url = st.text_input(
                    "Rerank Base URL",
                    value=default_rr_url,
                    key=f"cfg_rr_url_{preset_name}",
                )

            rr_options = list(
                dict.fromkeys(
                    [
                        *(m for m in remote_models if "rerank" in m.lower()),
                        *preset["rerank_models"],
                    ]
                )
            )
            rerank_model = select_or_custom_model(
                "Rerank Model",
                rr_options,
                current_cfg.get("rerank_model", "BAAI/bge-reranker-v2-m3"),
                key_prefix=f"rr_{preset_name}",
            )

            save_to_env = st.checkbox("同时保存到本地 .env", value=True)
            if st.button("应用配置", type="primary", width="stretch"):
                payload: dict[str, Any] = {
                    "llm_base_url": llm_base_url,
                    "llm_model": llm_model,
                    "embedding_base_url": emb_base_url,
                    "embedding_model": emb_model,
                    "rerank_enabled": rerank_enabled,
                    "rerank_base_url": rerank_base_url,
                    "rerank_model": rerank_model,
                    "save_to_env": save_to_env,
                }
                if llm_api_key.strip():
                    payload["llm_api_key"] = llm_api_key.strip()
                if emb_api_key.strip():
                    payload["embedding_api_key"] = emb_api_key.strip()
                if rerank_api_key.strip():
                    payload["rerank_api_key"] = rerank_api_key.strip()

                try:
                    updated = update_model_config(backend_origin, payload)
                    st.success(
                        f"已生效！LLM=`{updated['llm_mode']}`，"
                        f"Emb=`{updated['embedding_mode']}`，"
                        f"Rerank=`{updated['rerank_mode']}`"
                    )
                    if emb_api_key.strip() or emb_model != current_cfg["embedding_model"] or emb_base_url != current_cfg["embedding_base_url"]:
                        st.info("你更新了向量配置，记得点下方「重建文档向量」以切换到真实向量。")
                except httpx.HTTPStatusError as exc:
                    st.error(exc.response.json().get("detail", "配置未保存"))
                except httpx.HTTPError as exc:
                    st.error(f"更新配置失败：{exc}")

            if st.button("🔄 重建 data/ 文档向量", width="stretch"):
                with st.spinner("正在使用当前 Embedding 配置重建全部向量…"):
                    try:
                        res = rebuild_vectors(backend_origin)
                        st.success(f"重建完成：处理 {res.get('processed', 0)} 篇文档。")
                    except httpx.HTTPError as exc:
                        st.error(f"重建失败：{exc}")

    st.divider()
    if st.button("清空对话记录", width="stretch"):
        st.session_state.messages = []
        st.rerun()

def compare_retrieval(origin, top_k, source_filter):
    st.title("检索对比")
    st.caption("同一问题和知识库，分别比较两种检索方式。默认组合只使用本地数据，不调用远程模型。")
    modes = {"PostgreSQL 全文": "keyword", "中文 BM25": "bm25", "向量": "vector",
             "向量 + 全文": "hybrid_fts", "向量 + BM25": "hybrid"}
    with st.form("compare"):
        query = st.text_input("测试问题", "怎么让接口返回用户信息时自动去掉密码字段")
        left, right = st.columns(2)
        a = left.selectbox("方案 A", list(modes))
        b = right.selectbox("方案 B", list(modes), index=1)
        rerank = st.checkbox("两组均使用已配置的远程精排", value=False)
        st.caption("含向量的方案会使用当前向量模型。勾选精排后可能产生额外费用。")
        run = st.form_submit_button("对比检索", type="primary")
    if not run or not query.strip():
        return
    for column, label in zip(st.columns(2), (a, b)):
        with column:
            st.subheader(label)
            try:
                response = httpx.post(
                    f"{origin}/api/v1/search",
                    json={"query": query, "top_k": top_k, "source_filter": source_filter,
                          "mode": modes[label], "use_rerank": rerank},
                    timeout=120,
                )
                payload = response.raise_for_status().json()
            except httpx.HTTPError as exc:
                st.error(f"检索失败，{exc}")
                continue
            hits = payload["results"]
            st.caption(f"{len(hits)} 个片段 · {response.elapsed.total_seconds() * 1000:.0f} ms · 精排 {payload['rerank_mode']}")
            if not hits:
                st.info("未召回片段")
            for rank, item in enumerate(hits, 1):
                with st.expander(f"{rank} · {item['source']}", expanded=rank == 1):
                    st.caption(item.get("heading_path") or "正文")
                    st.text(item["content"])


def show_report():
    root = Path(__file__).resolve().parent / "docs" / "results"
    st.title("评测报告")
    st.caption("项目自带的验收快照 · 本页不会发起模型请求")
    report = json.loads((root / "offline.json").read_text(encoding="utf-8"))
    sample = json.loads((root / "sample.json").read_text(encoding="utf-8"))
    left, middle, right = st.columns(3)
    left.metric("文档", report["health"]["documents"])
    middle.metric("片段", report["health"]["chunks"])
    right.metric("真实模型抽测", f"{len(sample['rows'])} 题")
    st.subheader("离线检索")
    part = st.radio("题集", ["独立验收", "开发集", "全部可回答题"], horizontal=True)
    group = {"独立验收": "acceptance", "开发集": "development"}.get(part)
    labels = {"vector": "本地哈希", "keyword": "全文", "bm25": "中文 BM25",
              "hybrid_fts": "哈希 + 全文", "hybrid": "哈希 + BM25"}
    rows = []
    for mode, summary in report["summaries"].items():
        metrics = summary[group] if group else summary
        rows.append({"方案": labels[mode], "题数": metrics["n"],
                     "文件命中@5": f"{metrics['source_hit@5']:.1%}",
                     "证据命中@5": f"{metrics['evidence_hit@5']:.1%}",
                     "证据 MRR@5": round(metrics["evidence_mrr@5"], 3),
                     "P95 (ms)": metrics["p95_ms"]})
    st.dataframe(rows, hide_index=True)
    st.caption("证据命中要求目标文件的同一片段包含全部标注词。离线向量使用本地哈希，未调用语义模型和精排。")
    st.subheader("真实模型抽测")
    for row in sample["rows"]:
        result = ("拒答" if row["refused"] else
                  "命中标注证据" if row["cited_evidence"] else "需复核引用")
        with st.expander(f"{result} · {row['query']}"):
            st.write(f"耗时 {row['ms'] / 1000:.2f} 秒 · 精排 {row['rerank']}")
            st.write("检索来源", list(dict.fromkeys(row["sources"])))
            if row["id"] == "zh_q8":
                st.caption("已召回中间件和计时说明，但引用中缺少包含 call_next 和 perf_counter 的完整代码片段。")
    st.caption("仅 5 题抽测，不代表完整系统准确率。")


if page == "评测报告":
    show_report()
    st.stop()
if page == "检索对比":
    compare_retrieval(backend_origin, top_k, source_filter)
    st.stop()

# --- Main UI ---
st.title("技术文档问答")
mode_label = "SSE 打字机流式 (`/api/v1/qa/stream`)" if use_stream else "非流式一次性返回 (`/api/v1/qa`)"
st.caption(f"向量 + 中文 BM25 混合检索 ｜ {mode_label}")
try:
    health = httpx.get(f"{backend_origin}/health", timeout=3).raise_for_status().json()
    st.caption(f"{health['documents']} 篇文档 · {health['chunks']} 个片段 · 精排 {health['rerank_mode']}")
    if not health["documents"]:
        st.info("知识库为空。请先在侧栏模型配置中检查向量模型并重建 data/ 文档向量。")
    if health.get("stale_documents"):
        st.warning(f"{health['stale_documents']} 篇文档的向量与当前配置不一致，暂只参与关键词检索。请重建目录文档并重新上传其他来源。")
except (httpx.HTTPError, ValueError):
    st.warning("暂时无法读取知识库状态，请检查后端服务。")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"], msg.get("meta"))

question = st.chat_input("输入关于 FastAPI / pgvector / RAG 的技术问题…")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    active_url = stream_api_url if use_stream else qa_api_url
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_text = ""
        sources: list[dict[str, Any]] = []
        meta: dict[str, Any] = {"stream": use_stream}

        try:
            if use_stream:
                for event_name, payload in iter_sse_events(
                    api_url=stream_api_url,
                    question=question,
                    top_k=top_k,
                    source_filter=source_filter,
                ):
                    if event_name == "citations":
                        sources = [
                            {**item, "index": idx}
                            for idx, item in enumerate(payload.get("citations", []), 1)
                        ]
                        meta.update(
                            {
                                "embedding_mode": payload.get("embedding_mode"),
                                "llm_mode": payload.get("llm_mode"),
                                "rerank_mode": payload.get("rerank_mode"),
                            }
                        )
                    elif event_name == "delta":
                        full_text += payload.get("text", "")
                        placeholder.markdown(full_text + "▌")
                    elif event_name == "done":
                        break
                else:
                    raise httpx.ReadError("流式响应中断，请重试。")
            else:
                with st.spinner("正在检索并生成回答…"):
                    data = request_qa(
                        api_url=qa_api_url,
                        question=question,
                        top_k=top_k,
                        source_filter=source_filter,
                    )
                full_text = data.get("answer") or ""
                citations = data.get("citations") or []
                sources = [
                    {**item, "index": idx}
                    for idx, item in enumerate(citations, start=1)
                ]
                meta.update(
                    {
                        "embedding_mode": data.get("embedding_mode"),
                        "llm_mode": data.get("llm_mode"),
                        "cache_hit": data.get("cache_hit"),
                        "rerank_mode": data.get("rerank_mode"),
                        "latency_ms": data.get("latency_ms"),
                    }
                )

            final_text = full_text.strip() or "（模型未返回内容）"
            placeholder.markdown(final_text)
            render_sources(sources, meta)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": final_text,
                    "sources": sources,
                    "meta": meta,
                }
            )
        except httpx.ConnectError:
            err = f"无法连接到 `{active_url}`，请确认 FastAPI 服务已启动（端口 8000）且 WSL2 容器在线。"
            placeholder.error(err)
            st.session_state.messages.append({"role": "assistant", "content": err})
        except httpx.HTTPError as exc:
            err = f"请求接口失败：{exc}"
            placeholder.error(err)
            st.session_state.messages.append({"role": "assistant", "content": err})
