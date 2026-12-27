"""Shared, deterministic checks. Keyword presence is a proxy, not a factuality judge."""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = ("golden_qa", "zh_paraphrases", "acceptance")


def cases():
    return [
        case for name in DATASETS
        for case in json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))
    ]


def ranks(case, citations):
    source_rank = evidence_rank = None
    for i, item in enumerate(citations, 1):
        if item["source"] in case["expected_sources"]:
            source_rank = source_rank or i
            if all(k.casefold() in item["content"].casefold()
                   for k in case.get("expected_keywords", [])):
                evidence_rank = i
                break
    return {"source_rank": source_rank, "evidence_rank": evidence_rank}


def answer_checks(case, result):
    answer = result["answer"]
    cites = result["citations"]
    refs = [int(i) for i in re.findall(r"\[(\d+)\]", answer)]
    valid = [cites[i - 1] for i in refs if 1 <= i <= len(cites)]
    return {
        "refused": "未找到足够信息" in answer,
        "citation_ids": refs,
        "ids_valid": bool(refs) and len(valid) == len(refs),
        "cited_evidence": ranks(case, valid)["evidence_rank"] is not None,
        "terms_in_answer": bool(case.get("expected_keywords")) and all(
            term.casefold() in answer.casefold() for term in case["expected_keywords"]
        ),
    }


def p95(values):
    return round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 2) if values else None


def summarize(rows, k=5):
    if not rows:
        raise ValueError("At least one answerable query is required")
    summary = {"n": len(rows), "p95_ms": p95([r["ms"] for r in rows])}
    for key in ("source", "evidence"):
        positions = [row[f"{key}_rank"] for row in rows]
        for cutoff in sorted({1, 3, k}):
            if cutoff <= k:
                summary[f"{key}_hit@{cutoff}"] = round(
                    sum(bool(r and r <= cutoff) for r in positions) / len(rows), 4
                )
        summary[f"{key}_mrr@{k}"] = round(
            sum(1 / r for r in positions if r and r <= k) / len(rows), 4
        )
    return summary
