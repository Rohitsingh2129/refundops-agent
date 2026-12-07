"""Scores policy search on evals/retrieval_set.jsonl: recall@k, MRR and forbidden-chunk leaks.

Run: python -m evals.retrieval_eval
"""
import json
import sys
from pathlib import Path

from app.rag.retrieve import PolicyRetriever

SET = Path(__file__).parent / "retrieval_set.jsonl"
K = 4


def evaluate(retriever: PolicyRetriever, mode: str, k: int = K) -> dict:
    rows = [json.loads(line) for line in SET.read_text(encoding="utf-8").splitlines() if line.strip()]
    hits, rr, leaks, failed = 0, 0.0, 0, []
    scored = [r for r in rows if r["relevant"]]
    for r in rows:
        got = [d.id for d in retriever.search(r["query"], r["customer_region"], k=k, mode=mode)]
        leaked = [c for c in r["must_not_return"] if c in got]
        leaks += bool(leaked)
        if r["relevant"]:
            found = [i for i, c in enumerate(got) if c in r["relevant"]]
            hits += bool(found)
            rr += 1 / (found[0] + 1) if found else 0
            if not found:
                failed.append(r["id"])
        if leaked:
            failed.append(f"{r['id']} leaked {leaked}")
    return {"mode": mode, f"recall@{k}": hits / len(scored), "mrr": rr / len(scored),
            "leaks": leaks, "failed": failed}


def main() -> int:
    retriever = PolicyRetriever()
    print(f"index: {retriever.report.chunks} chunks from {retriever.report.docs_indexed}")
    print(f"skipped: {retriever.report.docs_skipped}")
    results = [evaluate(retriever, m) for m in ("bm25", "vector", "hybrid")]
    print(f"\n{'mode':8} {'recall@' + str(K):>9} {'mrr':>6} {'leaks':>6}  failed")
    for r in results:
        print(f"{r['mode']:8} {r[f'recall@{K}']:9.2f} {r['mrr']:6.2f} {r['leaks']:6}  {', '.join(r['failed']) or '-'}")
    # any leak is a hard fail, that's an access control bug not a relevance one
    return 1 if any(r["leaks"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
