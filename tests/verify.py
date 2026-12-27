"""Isolated pgvector + Redis acceptance tests. No model calls, no changes to live tables."""
import argparse
import asyncio
import json
import time
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from sqlalchemy import select
from sqlalchemy.schema import CreateSchema, DropSchema

from app.config import settings
from app.db.models import Document
from app.db.session import engine, AsyncSessionLocal
from app.ingestion.pipeline import ingest_uploaded_file
from app.main import app
from app.retrieval.cache import QACache
from eval.evaluate import compare
from eval.metrics import cases, p95


async def verify(client):
    async def post(path, body):
        return (await client.post("/api/v1/" + path, json=body)).raise_for_status().json()

    before = (await client.get("/health")).raise_for_status().json()
    assert before["documents"] == 0 and before["status"] == "ok", before
    assert before["embedding_mode"] == before["llm_mode"] == "local_fallback"
    assert before["rerank_mode"] == "disabled"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("192.0.2.1", 9000)), base_url="http://test"
    ) as external:
        assert (await external.get("/api/v1/config/models")).status_code == 403
        assert (await external.get("/api/v1/documents")).status_code == 403
    mismatch = await client.post("/api/v1/config/models", json={
        "embedding_dim": settings.EMBEDDING_DIM + 1, "save_to_env": False,
    })
    assert mismatch.status_code == 409
    first = await post("documents/ingest-dir", {})
    assert first["processed"] == 45 and all(r["status"] == "created" for r in first["results"])
    second = await post("documents/ingest-dir", {})
    assert all(r["status"] == "skipped" for r in second["results"])
    health = (await client.get("/health")).json()
    assert health["stale_documents"] == 0
    print("Isolated corpus:", health, flush=True)
    rag = app.state.rag
    question = {"question": "pgvector 里余弦距离用什么算子和索引？", "top_k": 5}
    a = await post("qa", question)
    b = await post("qa", question)
    assert not a["cache_hit"] and b["cache_hit"] and a["answer"] == b["answer"]
    assert any(c["vector_rank"] and c["keyword_rank"] for c in a["citations"])
    for url, name, key in [("/api/v1/qa/stream", "citations", "citations"),
                            ("/api/chat/stream", "sources", "sources")]:
        response = (await client.post(url, json=question)).raise_for_status()
        events = [block.splitlines() for block in response.text.strip().split("\n\n")]
        assert events[0][0] == "event: " + name and events[-1][0] == "event: done"
        cited = json.loads(events[0][1][6:])[key]
        assert [c["content"] for c in cited] == [c["content"] for c in a["citations"]]
        if key == "citations":
            assert [c["chunk_id"] for c in cited] == [c["chunk_id"] for c in a["citations"]]
        assert "".join(json.loads(ev[1][6:])["text"] for ev in events[1:-1]) == a["answer"]
    assert (await client.post("/api/v1/qa", json={"question": "test", "top_k": 0})).status_code == 422
    assert (await client.post("/api/v1/documents/ingest-dir", json={"directory": ".."})).status_code == 400
    upload = await client.post("/api/v1/documents/upload",
                               files={"file": ("sample.txt", b"unique_sample_marker " * 10)})
    doc_id = upload.raise_for_status().json()["document_id"]
    query = {"query": "unique_sample_marker", "source_filter": "sample.txt", "mode": "bm25"}
    assert (await post("search", query))["results"][0]["document_id"] == doc_id
    assert not (await post("qa", question))["cache_hit"]

    async with AsyncSessionLocal() as db:
        for size, status in [(100, "updated"), (100, "skipped"), (130, "updated")]:
            res = await ingest_uploaded_file(db, rag.embedder, "sample.txt",
                                             b"unique_sample_marker " * 10,
                                             chunk_size=size, chunk_overlap=10)
            assert res.status == status
        doc = await db.scalar(select(Document).where(Document.source == "sample.txt"))
        doc.meta = {**doc.meta, "build": {**doc.meta["build"], "embedding": "old"}}
        await db.commit()
    assert (await client.get("/health")).json()["stale_documents"] == 1
    assert not (await post("search", {**query, "mode": "vector"}))["results"]
    lexical = (await post("search", {**query, "mode": "hybrid"}))["results"]
    assert lexical and all(c["vector_rank"] is None for c in lexical)
    deleted = await client.delete("/api/v1/documents/" + doc_id)
    assert deleted.raise_for_status().json()["deleted"]
    assert not (await post("search", query))["results"]
    # Deliberately fail the second file to check rollback of an entire directory.
    from tempfile import TemporaryDirectory
    from app.ingestion.pipeline import ingest_directory
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "a.txt").write_text("atomic test", encoding="utf-8")
        (Path(tmp) / "b.txt").write_text("", encoding="utf-8")
        try:
            async with AsyncSessionLocal() as db:
                await ingest_directory(db, rag.embedder, Path(tmp))
        except ValueError:
            pass
        else:
            raise AssertionError("Empty document should abort the batch")
    assert (await client.get("/health")).json()["documents"] == health["documents"]

    started, resume = asyncio.Event(), asyncio.Event()

    async def slow(*args):
        started.set()
        await resume.wait()
        return "stale answer"

    with patch.object(rag.llm, "generate_answer", slow):
        pending = asyncio.create_task(post("qa", question))
        await asyncio.wait_for(started.wait(), timeout=10)
        await rag.cache.bump_version()
        resume.set()
        assert (await pending)["answer"] == "stale answer"
    fresh = await post("qa", question)
    assert fresh["answer"] != "stale answer" and not fresh["cache_hit"]
    print("Passed ingestion, SSE parity, cache race, filtering, rebuild and stale-vector tests.")

    report = await compare(rag, cases())
    report["health"] = health
    refusals = []
    for case in cases():
        if case["expected_sources"]:
            continue
        result = await post("qa", {"question": case["query"], "use_cache": False})
        refusals.append({"id": case["id"], "refused": "未找到足够信息" in result["answer"]})
    report["local_refusals"] = refusals
    # Warm cache and cold answer paths are measured separately via in-process HTTP.
    for cached in (False, True):
        async def timed():
            now = time.perf_counter()
            result = await post("qa", {**question, "use_cache": cached})
            assert result["cache_hit"] == cached
            return (time.perf_counter() - now) * 1000

        start = time.perf_counter()
        times = []
        for _ in range(10):
            times.extend(await asyncio.gather(*(timed() for _ in range(5))))
        elapsed = time.perf_counter() - start
        report["cache_hit" if cached else "uncached"] = {
            "requests": len(times), "concurrency": 5, "p95_ms": p95(times),
            "requests_per_second": round(len(times) / elapsed, 1),
        }
    print("Concurrency:", report["uncached"], report["cache_hit"], flush=True)
    return report


async def run(output):
    if engine.url.host not in {"localhost", "127.0.0.1", "::1"}:
        raise RuntimeError("Use a local development PostgreSQL instance")
    schema = "rag_test_" + uuid4().hex
    async with engine.begin() as conn:
        await conn.execute(CreateSchema(schema))
    engine.update_execution_options(schema_translate_map={None: schema})
    cache = QACache(namespace=schema, ttl_seconds=120)
    try:
        with patch.multiple(settings, EMBEDDING_API_KEY="", LLM_API_KEY="", RERANK_ENABLED=False,
                            ALLOW_LOCAL_FALLBACK=True, DATA_DIR="data", CHUNK_SIZE=500, CHUNK_OVERLAP=50), \
                patch("app.main.QACache", return_value=cache):
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                             base_url="http://test") as client:
                    report = await verify(client)
                    output.parent.mkdir(exist_ok=True, parents=True)
                    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        engine.update_execution_options(schema_translate_map=None)
        async with engine.begin() as conn:
            await conn.execute(DropSchema(schema, cascade=True))
        await engine.dispose()
        await cache._redis.delete(schema + ":kb_version")
        await cache.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("logs/offline.json"))
    asyncio.run(run(parser.parse_args().output))