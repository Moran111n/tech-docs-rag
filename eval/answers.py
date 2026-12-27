"""Opt-in end-to-end evaluation on the configured API. This may incur API charges."""
import argparse
import json
import time
from pathlib import Path

import httpx

from eval.metrics import answer_checks, cases, ranks

SAMPLE = ("q1", "zh_q8", "zh_q9", "t04", "t27")


def stream_result(client, payload):
    answer = []
    result = {}
    event = ""
    with client.stream("POST", "/api/v1/qa/stream", json=payload) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "citations":
                    result = data
                if event == "delta":
                    answer.append(data["text"])
                if event == "done" and data["status"] == "ok":
                    return dict(result, answer="".join(answer))
    raise RuntimeError("Incomplete SSE response")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Run all 50 questions")
    parser.add_argument("--output", type=Path, default=Path("logs/answers.json"))
    args = parser.parse_args()
    selected = [c for c in cases() if args.all or c["id"] in SAMPLE]
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=180, trust_env=False) as client:
        health = client.get("/health").raise_for_status().json()
        if health.get("stale_documents") != 0:
            raise RuntimeError("Update the server and rebuild incompatible indexes first")
        for i, case in enumerate(selected):
            start = time.perf_counter()
            payload = {"question": case["query"], "top_k": 5, "use_cache": False}
            if i % 2:
                result = stream_result(client, payload)
            else:
                result = client.post("/api/v1/qa", json=payload).raise_for_status().json()
            row = {
                "id": case["id"], "query": case["query"], "stream": bool(i % 2),
                "ms": round((time.perf_counter() - start) * 1000, 2),
                "rerank": result["rerank_mode"], "answer": result["answer"],
                "sources": [c["source"] for c in result["citations"]],
                **ranks(case, result["citations"]), **answer_checks(case, result),
                "citations": result["citations"],
            }
            rows.append(row)
            args.output.write_text(json.dumps({"health": health, "rows": rows},
                                             ensure_ascii=False, indent=2), encoding="utf-8")
            print(row["id"], row["ms"], row["rerank"], row["evidence_rank"],
                  row["citation_ids"], row["refused"], flush=True)


if __name__ == "__main__":
    main()
