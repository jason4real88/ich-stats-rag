"""Keyword (BM25), vector, and hybrid retrieval over the indexed chunks.

Hybrid search fuses the BM25 and vector rankings with reciprocal rank fusion (RRF).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from .config import DEFAULT_CHUNK_WORDS, DEFAULT_OVERLAP_WORDS, DEFAULT_TOP_K
from .ingest import Chunk, load_chunks

METHODS = ("bm25", "vector", "hybrid")
RRF_K = 60
CANDIDATES = 50

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with "
    "should may can which what when how why does do".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in _STOPWORDS]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse several ranked lists of ids. Each id scores sum(1 / (k + rank)), rank starting at 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class Retriever:
    def __init__(self, words: int = DEFAULT_CHUNK_WORDS, overlap: int = DEFAULT_OVERLAP_WORDS):
        self.words, self.overlap = words, overlap
        self.chunks = load_chunks(words, overlap)
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])
        self._collection = None

    @property
    def collection(self):
        if self._collection is None:
            from .index import chroma_client, collection_name  # deferred: BM25-only use needs no model

            self._collection = chroma_client().get_collection(collection_name(self.words, self.overlap))
        return self._collection

    def bm25_ranking(self, query: str, n: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [(self.chunks[i].chunk_id, float(scores[i])) for i in order]

    def vector_ranking(self, query: str, n: int) -> list[tuple[str, float]]:
        from .index import embed_query

        res = self.collection.query(query_embeddings=[embed_query(query).tolist()], n_results=n)
        # Chroma returns cosine distance; convert to similarity for readability.
        return [(cid, 1.0 - float(d)) for cid, d in zip(res["ids"][0], res["distances"][0])]

    def search(self, query: str, k: int = DEFAULT_TOP_K, method: str = "hybrid") -> list[Hit]:
        if method == "bm25":
            ranked = self.bm25_ranking(query, k)
        elif method == "vector":
            ranked = self.vector_ranking(query, k)
        elif method == "hybrid":
            n = max(CANDIDATES, k)
            fused = reciprocal_rank_fusion(
                [[cid for cid, _ in self.bm25_ranking(query, n)], [cid for cid, _ in self.vector_ranking(query, n)]]
            )
            ranked = fused[:k]
        else:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
        return [Hit(self.by_id[cid], score, rank) for rank, (cid, score) in enumerate(ranked, start=1)]
