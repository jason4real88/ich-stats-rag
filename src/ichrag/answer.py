"""Answer a question with Claude, grounded in retrieved guidance excerpts, with citations.

Each retrieved chunk is passed as a plain-text `document` block with citations enabled, so the
API returns the exact excerpt behind each claim. The prompt tells Claude to say when the excerpts
do not answer the question instead of falling back on outside knowledge.

Usage: python -m ichrag.answer "What is an intercurrent event?"
"""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache

import anthropic

from .config import ANSWER_EFFORT, ANSWER_MODEL, DEFAULT_TOP_K, source_lookup
from .retrieve import Hit, Retriever

NOT_FOUND = "The indexed guidance does not answer this question."

SYSTEM_PROMPT = f"""You answer questions about clinical-trial statistics for statisticians, using only the regulatory guidance excerpts supplied as documents.

- Base every statement on the excerpts and cite them. Do not add facts from outside the excerpts, even if you know them.
- If the excerpts do not contain the answer, reply exactly: "{NOT_FOUND}"
- Answer in 2 to 5 sentences, using the guidance's own terminology."""

# Opt in to server-side refusal fallbacks (routes by refusal category; see the Claude API docs).
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@lru_cache(maxsize=1)
def client() -> anthropic.Anthropic:
    return anthropic.Anthropic()


def to_document_blocks(hits: list[Hit]) -> list[dict]:
    sources = source_lookup()
    blocks = []
    for h in hits:
        src = sources[h.chunk.doc_id]
        pages = f"p. {h.chunk.page_start}" if h.chunk.page_start == h.chunk.page_end else f"pp. {h.chunk.page_start}-{h.chunk.page_end}"
        blocks.append(
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": h.chunk.text},
                "title": f"{src['short']}, {pages}",
                "context": f"Excerpt from {src['title']}",
                "citations": {"enabled": True},
            }
        )
    return blocks


def answer(question: str, retriever: Retriever, k: int = DEFAULT_TOP_K, method: str = "hybrid") -> dict:
    hits = retriever.search(question, k=k, method=method)
    response = client().beta.messages.create(
        model=ANSWER_MODEL,
        max_tokens=16000,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        output_config={"effort": ANSWER_EFFORT},
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": [*to_document_blocks(hits), {"type": "text", "text": question}]}],
    )

    retrieved = [
        {"chunk_id": h.chunk.chunk_id, "doc_id": h.chunk.doc_id, "pages": [h.chunk.page_start, h.chunk.page_end]}
        for h in hits
    ]
    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None) if response.stop_details else None
        return {"question": question, "answer": None, "refused": True, "refusal_category": category,
                "sources": [], "retrieved": retrieved, "model": response.model}

    # Stitch text blocks together; number each distinct cited chunk [1], [2], ...
    parts: list[str] = []
    sources: list[dict] = []
    seen: dict[int, int] = {}
    for block in response.content:
        if block.type != "text":
            continue
        parts.append(block.text)
        marks = []
        for cit in getattr(block, "citations", None) or []:
            idx = getattr(cit, "document_index", None)
            if idx is None or idx >= len(hits):
                continue
            if idx not in seen:
                seen[idx] = len(seen) + 1
                h = hits[idx]
                sources.append(
                    {
                        "n": seen[idx],
                        "chunk_id": h.chunk.chunk_id,
                        "doc_id": h.chunk.doc_id,
                        "title": source_lookup()[h.chunk.doc_id]["title"],
                        "pages": [h.chunk.page_start, h.chunk.page_end],
                        "cited_text": cit.cited_text,
                    }
                )
            marks.append(seen[idx])
        if marks:
            parts.append("".join(f"[{m}]" for m in sorted(set(marks))))

    return {
        "question": question,
        "answer": "".join(parts).strip(),
        "refused": False,
        "truncated": response.stop_reason == "max_tokens",
        "sources": sources,
        "retrieved": retrieved,
        "model": response.model,
        "usage": {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--method", default="hybrid")
    args = parser.parse_args(argv)
    try:
        result = answer(args.question, Retriever(), k=args.k, method=args.method)
    except anthropic.AuthenticationError:
        print("No valid Anthropic credentials: set ANTHROPIC_API_KEY or run `ant auth login`.", file=sys.stderr)
        return 1
    if result["refused"]:
        print(f"The model declined to answer (category: {result['refusal_category']}).")
        return 0
    print(result["answer"], "\n")
    for s in result["sources"]:
        p = s["pages"]
        print(f"[{s['n']}] {s['title']}, p. {p[0]}" + (f"-{p[1]}" if p[1] != p[0] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
