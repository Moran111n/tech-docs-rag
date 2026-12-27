"""Compare retrieval modes on the configured database. Vector modes use the configured embedder."""
import argparse
import asyncio
import json
import time
from pathlib import Path

from app.db.session import AsyncSessionLocal, engine
from app.llm.client import LLMClient
from app.llm.embeddings import EmbeddingClient
from app.retrieval.cache import QACache
from app.retrieval.service import RAGService
from eval.metrics import cases, ranks, summarize

MODES = ("keyword", "bm25", "vector", "hybrid_fts", "hybrid")


async def compare(service, dataset, top_k=5, modes=MODES, verbose=False):
    summaries = {}
    rows = []
    for mode in modes:
        group = []
        async with AsyncSessionLocal() as db:
            for case in dataset:
                if not case["expected_sources"]:
                    continue
                started = time.perf_counter()
                chunks = await service.search(
                    db, case["query"], top_k=top_k,
                    mode="hybrid" if mode == "rerank" else mode, use_rerank=mode == "rerank",
                )
                elapsed = (time.perf_counter() - started) * 1000
                citations = [c.to_dict() for c in chunks]
                row = {
                    "mode": mode, "id": case["id"], "group": case.get("group", "custom"),
                    "ms": round(elapsed, 3), "rerank": service.rerank_status(chunks, mode == "rerank"),
                    "top_sources": [c.source for c in chunks],
                    **ranks(case, citations),
                }
                group.append(row)
                if verbose:
                    print(json.dumps(row, ensure_ascii=False))
        rows.extend(group)
        summary = summarize(group, top_k)
        summary["fallbacks"] = sum(r["rerank"] == "fallback" for r in group)
        for name, labels in [
            ("development", {"original", "paraphrase"}),
            ("acceptance", {"identifier", "natural", "contrast"}),
            ("paraphrase", {"paraphrase"}),
        ]:
            subset = [r for r in group if r["group"] in labels]
            if subset:
                summary[name] = summarize(subset, top_k)
        summaries[mode] = summary
        print(f"{mode:12} n={summary['n']} file@{top_k}={summary[f'source_hit@{top_k}']:.1%} "
              f"evidence@{top_k}={summary[f'evidence_hit@{top_k}']:.1%} "
              f"MRR={summary[f'evidence_mrr@{top_k}']:.3f} P95={summary['p95_ms']}ms "
              f"fallbacks={summary['fallbacks']}", flush=True)
    return {
        "top_k": top_k, "embedding": service.embedder.mode,
        "embedding_model": service.embedder.model if service.embedder.use_remote else "hash-v1",
        "summaries": summaries, "rows": rows,
    }


async def run(args):
    dataset = json.loads(args.dataset.read_text(encoding="utf-8")) if args.dataset else cases()
    service = RAGService(EmbeddingClient(), LLMClient(), QACache())
    try:
        if "rerank" in args.modes and not service.reranker.use_remote:
            raise ValueError("Reranking is disabled. Configure it before evaluating this mode.")
        report = await compare(service, dataset, args.top_k, args.modes, args.verbose)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        await service.embedder.aclose()
        await service.llm.aclose()
        await service.cache.aclose()
        await service.reranker.aclose()
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--top-k", type=int, default=5, choices=range(1, 21))
    parser.add_argument("--modes", nargs="+", choices=(*MODES, "rerank"), default=MODES)
    parser.add_argument("--output", type=Path, default=Path("logs/retrieval.json"))
    parser.add_argument("--verbose", action="store_true")
    asyncio.run(run(parser.parse_args()))