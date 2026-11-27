"""Retrieval eval: hit@1 on answerable questions and the reranker-score cutoff that best separates
answerable from unanswerable ones. No API calls.

    python -m eval.run            # uses the models configured in app/rag.py (env vars)
"""
import json
from pathlib import Path

from app import rag

ROOT = Path(__file__).parent


def main():
    index = rag.Index(None, rag.fastembed_embedder(), rag.fastembed_reranker())
    index.ingest(ROOT.parent / "docs")
    cases = json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))

    rows = []  # (best score, should answer, top-1 correct)
    for case in cases:
        hits = index.search(case["q"])
        top = hits[0] if hits else None
        ok = bool(top and case["source"] and (top.chunk.source, top.chunk.section) == (case["source"], case["section"]))
        rows.append((top.rerank_score if top else float("-inf"), case["source"] is not None, ok))
        print(f"{rows[-1][0]:7.2f}  {'OK ' if ok else ('-- ' if not case['source'] else 'MISS')}  {case['q']}")

    answerable = [r for r in rows if r[1]]
    print(f"\nhit@1 (answerable): {sum(r[2] for r in answerable)}/{len(answerable)}")

    # Best cutoff: answer when score >= t. Correct = answerable and top-1 right and above t,
    # or unanswerable and below t.
    def accuracy(t):
        return sum((s >= t and a and ok) or (s < t and not a) for s, a, ok in rows) / len(rows)

    candidates = sorted({s for s, _, _ in rows})
    best = max(candidates, key=accuracy)
    print(f"best MIN_RERANK_SCORE ≈ {best:.2f}  (accuracy {accuracy(best):.0%}; current {rag.MIN_RERANK_SCORE}: {accuracy(rag.MIN_RERANK_SCORE):.0%})")


if __name__ == "__main__":
    main()
