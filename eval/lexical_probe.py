"""Offline diagnostic for the local corpus. Run python -m eval.lexical_probe.

Pass --compare-local to also query the local keyword endpoint with reranking off.
Each result is a chunk, scored against file labels.
"""
import argparse
import json
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from app.ingestion.chunker import chunk_document
from app.ingestion.loader import load_file
from app.retrieval.bm25 import BM25

ROOT = Path(__file__).resolve().parents[1]


def keyword_search(query: str) -> list[str]:
    body = {"query": query, "mode": "keyword", "top_k": 5, "use_rerank": False}
    request = Request(
        "http://127.0.0.1:8000/api/v1/search",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({})).open(request, timeout=10) as response:
        result = json.load(response)
    if result["mode"] != "keyword" or result["rerank_mode"] != "disabled":
        raise ValueError("Unexpected search mode")
    return [row["source"] for row in result["results"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-local", action="store_true")
    args = parser.parse_args()
    data = ROOT / "data"
    chunks = [
        (path.name, chunk.content)
        for path in sorted(data.glob("*.md"))
        for chunk in chunk_document(load_file(path, data).content, 500, 50)
    ]
    if not chunks:
        raise ValueError("No Markdown chunks found in data/")
    index = BM25([(i, source, content) for i, (source, content) in enumerate(chunks)])
    print(f"Chunks={len(chunks)} size=500 overlap=50 k1=1.2 b=0.75")

    def search(query: str) -> list[str]:
        return [chunks[i][0] for i, _ in index.rank(query, 5)]

    def report(name, method, retrieve):
        cases = json.loads((ROOT / "eval" / f"{name}.json").read_text(encoding="utf-8"))
        ranks = []
        for case in cases:
            sources = retrieve(case["query"])
            rank = next(
                (i for i, src in enumerate(sources, 1) if src in case["expected_sources"]),
                None,
            )
            ranks.append(rank)
            print(case["id"], rank, sources)
        hits = [sum(r is not None and r <= k for r in ranks) for k in (1, 3, 5)]
        mrr = sum(1 / r for r in ranks if r) / len(cases)
        print(f"{method} {name} n={len(cases)} Hit@1/3/5 counts={hits} MRR@5={mrr:.3f}")

    for name in ("golden_qa", "zh_paraphrases"):
        if args.compare_local:
            report(name, "keyword", keyword_search)
        report(name, "bigram_bm25", search)


if __name__ == "__main__":
    main()
