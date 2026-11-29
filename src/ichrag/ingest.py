"""Parse the guidance PDFs and split them into overlapping word-window chunks.

Each chunk keeps the document id and the page range it came from, so retrieval
can be scored against page-level gold labels and answers can cite pages.

Usage: python -m ichrag.ingest [--words 250] [--overlap 50]
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass

from pypdf import PdfReader

from .config import CHUNK_DIR, DEFAULT_CHUNK_WORDS, DEFAULT_OVERLAP_WORDS, RAW_DIR, load_sources


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page_start: int  # 1-indexed PDF page
    page_end: int
    text: str


def clean_page_text(text: str) -> str:
    text = text.replace("­", "")  # soft hyphens
    text = re.sub(r"-\n(?=[a-z])", "", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def read_pages(pdf_path) -> list[str]:
    return [clean_page_text(page.extract_text() or "") for page in PdfReader(pdf_path).pages]


def chunk_pages(doc_id: str, pages: list[str], words: int, overlap: int) -> list[Chunk]:
    """Slide a window of `words` words (step `words - overlap`) across the whole document."""
    if overlap >= words:
        raise ValueError("overlap must be smaller than the chunk size")
    tokens: list[str] = []
    page_of: list[int] = []
    for page_no, text in enumerate(pages, start=1):
        for tok in text.split():
            tokens.append(tok)
            page_of.append(page_no)

    chunks: list[Chunk] = []
    step = words - overlap
    for i, start in enumerate(range(0, max(len(tokens) - overlap, 1), step)):
        end = min(start + words, len(tokens))
        if start >= end:
            break
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}:{i:04d}",
                doc_id=doc_id,
                page_start=page_of[start],
                page_end=page_of[end - 1],
                text=" ".join(tokens[start:end]),
            )
        )
    return chunks


def chunk_file(words: int, overlap: int):
    return CHUNK_DIR / f"chunks_w{words}_o{overlap}.jsonl"


def build_chunks(words: int = DEFAULT_CHUNK_WORDS, overlap: int = DEFAULT_OVERLAP_WORDS) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for doc in load_sources():
        pdf = RAW_DIR / f"{doc['id']}.pdf"
        if not pdf.exists():
            raise FileNotFoundError(f"{pdf} missing - run `python -m ichrag.download` first")
        all_chunks.extend(chunk_pages(doc["id"], read_pages(pdf), words, overlap))
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    with open(chunk_file(words, overlap), "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    return all_chunks


def load_chunks(words: int = DEFAULT_CHUNK_WORDS, overlap: int = DEFAULT_OVERLAP_WORDS) -> list[Chunk]:
    path = chunk_file(words, overlap)
    if not path.exists():
        return build_chunks(words, overlap)
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", type=int, default=DEFAULT_CHUNK_WORDS)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP_WORDS)
    args = parser.parse_args(argv)
    chunks = build_chunks(args.words, args.overlap)
    by_doc: dict[str, int] = {}
    for c in chunks:
        by_doc[c.doc_id] = by_doc.get(c.doc_id, 0) + 1
    print(f"{len(chunks)} chunks ({args.words} words, {args.overlap} overlap): {by_doc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
