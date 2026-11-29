"""End-to-end answer evaluation (calls the Claude API: this costs money, roughly one answer + one judge call per question).

For each labelled question:
  * answer it with the RAG pipeline (hybrid retrieval, k=5),
  * check locally whether any cited excerpt overlaps the gold page(s)  -> "cites_gold",
  * ask an LLM judge (structured JSON output) whether the answer responds to the question
    and is fully supported by the cited excerpts                       -> "answers", "grounded".

The judge is a model and can be wrong: spot-check a sample of its verdicts by hand before quoting results.

Usage: python eval/run_answer_eval.py [--limit 10]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anthropic

from ichrag.answer import FALLBACK_BETA, NOT_FOUND, answer, client
from ichrag.config import JUDGE_EFFORT, JUDGE_MODEL
from ichrag.metrics import bootstrap_ci, is_relevant
from ichrag.retrieve import Retriever

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_eval import load_questions  # noqa: E402

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "answers_question": {"type": "boolean"},
        "grounded": {"type": "boolean"},
        "explanation": {"type": "string"},
    },
    "required": ["answers_question", "grounded", "explanation"],
    "additionalProperties": False,
}

JUDGE_PROMPT = """You are grading an answer produced by a retrieval-augmented assistant.

Question:
{question}

Cited excerpts:
{excerpts}

Answer:
{answer}

Grade two things:
- answers_question: true if the answer directly responds to the question (a reply that says the guidance does not answer it counts as false).
- grounded: true if every factual claim in the answer is supported by the cited excerpts above; false if any claim is unsupported or contradicted.
Give a one-sentence explanation."""


def judge(question: str, result: dict) -> dict:
    excerpts = "\n\n".join(f"[{s['n']}] {s['title']} (pp. {s['pages'][0]}-{s['pages'][1]}): {s['cited_text']}" for s in result["sources"])
    response = client().beta.messages.create(
        model=JUDGE_MODEL,
        max_tokens=16000,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        output_config={"effort": JUDGE_EFFORT, "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(question=question, excerpts=excerpts or "(none)", answer=result["answer"])}],
    )
    if response.stop_reason == "refusal":
        return {"answers_question": None, "grounded": None, "explanation": "judge refused"}
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="only evaluate the first N questions")
    args = parser.parse_args(argv)

    questions = load_questions()[: args.limit]
    retriever = Retriever()
    rows = []
    for q in questions:
        try:
            result = answer(q["question"], retriever)
        except anthropic.APIError as exc:
            print(f"{q['id']}: API error {exc}", file=sys.stderr)
            continue
        if result["refused"]:
            rows.append({"id": q["id"], "refused": True})
            continue
        cites_gold = any(is_relevant(s["doc_id"], s["pages"][0], s["pages"][1], q["doc_id"], q["gold_pages"]) for s in result["sources"])
        verdict = judge(q["question"], result)
        rows.append(
            {
                "id": q["id"],
                "question": q["question"],
                "answer": result["answer"],
                "not_found": result["answer"].startswith(NOT_FOUND),
                "n_citations": len(result["sources"]),
                "cites_gold": cites_gold,
                **verdict,
            }
        )
        print(f"{q['id']}: cites_gold={cites_gold} answers={verdict['answers_question']} grounded={verdict['grounded']}")

    graded = [r for r in rows if not r.get("refused")]
    summary = {"n": len(rows), "refused": len(rows) - len(graded)}
    for metric in ("cites_gold", "answers_question", "grounded", "not_found"):
        vals = [float(bool(r[metric])) for r in graded if r.get(metric) is not None]
        if vals:
            lo, hi = bootstrap_ci(vals)
            summary[metric] = {"mean": sum(vals) / len(vals), "ci95": [lo, hi]}
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "answer_results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
