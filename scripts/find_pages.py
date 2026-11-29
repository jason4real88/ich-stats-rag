"""Locate which PDF pages contain a phrase (case- and whitespace-insensitive). Used to label eval gold pages."""
import re
import sys

from ichrag.config import RAW_DIR
from ichrag.ingest import read_pages

_cache = {}


def norm(s):
    return re.sub(r"\s+", " ", s.lower().replace("-\n", "")).strip()


def pages_with(doc_id, phrase):
    if doc_id not in _cache:
        _cache[doc_id] = [norm(p) for p in read_pages(RAW_DIR / f"{doc_id}.pdf")]
    p = norm(phrase)
    return [i for i, t in enumerate(_cache[doc_id], start=1) if p in t]


if __name__ == "__main__":
    for line in sys.stdin:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        doc_id, phrase = line.split("|", 1)
        hits = pages_with(doc_id.strip(), phrase.strip())
        print(f"{doc_id.strip():24s} {len(hits):3d}  {hits[:12]}  <- {phrase.strip()}")
