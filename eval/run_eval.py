"""Retrieval evaluation: compare chunk sizes and retrieval methods on the labelled question set.

For every question we know the source document and the page(s) that answer it. A retrieved chunk
counts as relevant when it comes from that document and its page span covers a gold page.

Reports Hit@1/3/5 and MRR@10 with 95% percentile-bootstrap confidence intervals (resampling
questions), plus paired bootstrap differences between methods. Runs fully offline: no API calls.

Usage: python eval/run_eval.py [--configs 250:50 500:100] [--methods bm25 vector hybrid]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ichrag.metrics import bootstrap_ci, hit_at_k, is_relevant, paired_bootstrap_diff, reciprocal_rank
from ichrag.retrieve import METHODS, Retriever

HERE = Path(__file__).resolve().parent
KS = (1, 3, 5)
DEPTH = 10


def load_questions(path: Path = HERE / "questions.jsonl") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_config(retriever: Retriever, method: str, questions: list[dict]) -> dict:
    per_q = []
    for q in questions:
        hits = retriever.search(q["question"], k=DEPTH, method=method)
        rel = [is_relevant(h.chunk.doc_id, h.chunk.page_start, h.chunk.page_end, q["doc_id"], q["gold_pages"]) for h in hits]
        row = {"id": q["id"], "mrr": reciprocal_rank(rel, DEPTH), "top_chunks": [h.chunk.chunk_id for h in hits[:5]]}
        row.update({f"hit@{k}": hit_at_k(rel, k) for k in KS})
        per_q.append(row)
    summary = {}
    for metric in [f"hit@{k}" for k in KS] + ["mrr"]:
        vals = [r[metric] for r in per_q]
        lo, hi = bootstrap_ci(vals)
        summary[metric] = {"mean": sum(vals) / len(vals), "ci95": [lo, hi]}
    return {"summary": summary, "per_question": per_q}


def fmt(m: dict) -> str:
    return f"{m['mean']:.2f} ({m['ci95'][0]:.2f}–{m['ci95'][1]:.2f})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=["250:50", "500:100"], help="chunk words:overlap pairs")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--out", default=str(HERE / "results"))
    args = parser.parse_args(argv)

    questions = load_questions()
    results: dict[str, dict] = {}
    for cfg in args.configs:
        words, overlap = (int(x) for x in cfg.split(":"))
        retriever = Retriever(words, overlap)
        for method in args.methods:
            key = f"{method}@w{words}"
            results[key] = score_config(retriever, method, questions)
            print(f"{key:16s} " + "  ".join(f"{m}={fmt(v)}" for m, v in results[key]["summary"].items()))

    # Paired comparisons on Hit@5 and MRR within each chunk size (same questions, so differences are paired).
    comparisons = []
    for cfg in args.configs:
        w = cfg.split(":")[0]
        for a, b in [("hybrid", "bm25"), ("hybrid", "vector"), ("vector", "bm25")]:
            ka, kb = f"{a}@w{w}", f"{b}@w{w}"
            if ka in results and kb in results:
                for metric in ("hit@5", "mrr"):
                    va = [r[metric] for r in results[ka]["per_question"]]
                    vb = [r[metric] for r in results[kb]["per_question"]]
                    mean, lo, hi = paired_bootstrap_diff(va, vb)
                    comparisons.append({"a": ka, "b": kb, "metric": metric, "diff": mean, "ci95": [lo, hi]})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval_results.json").write_text(
        json.dumps({"n_questions": len(questions), "results": results, "comparisons": comparisons}, indent=2)
    )

    lines = [
        f"# Retrieval evaluation ({len(questions)} questions)",
        "",
        "Mean with 95% bootstrap CI (2,000 resamples of questions).",
        "",
        "| Config | Hit@1 | Hit@3 | Hit@5 | MRR@10 |",
        "|---|---|---|---|---|",
    ]
    for key, res in results.items():
        s = res["summary"]
        lines.append(f"| {key} | {fmt(s['hit@1'])} | {fmt(s['hit@3'])} | {fmt(s['hit@5'])} | {fmt(s['mrr'])} |")
    lines += ["", "## Paired differences", "", "| A − B | Metric | Difference (95% CI) |", "|---|---|---|"]
    for c in comparisons:
        lines.append(f"| {c['a']} − {c['b']} | {c['metric']} | {c['diff']:+.2f} ({c['ci95'][0]:+.2f} to {c['ci95'][1]:+.2f}) |")
    (out / "retrieval_report.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out / 'retrieval_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
