"""Embed chunks with a local model (fastembed, ONNX) and store them in a Chroma vector database.

Usage: python -m ichrag.index [--words 250] [--overlap 50]
"""

from __future__ import annotations

import argparse
from functools import lru_cache

import chromadb
import numpy as np
from fastembed import TextEmbedding

from .config import DEFAULT_CHUNK_WORDS, DEFAULT_OVERLAP_WORDS, EMBED_MODEL, INDEX_DIR
from .ingest import Chunk, load_chunks


@lru_cache(maxsize=1)
def embedder() -> TextEmbedding:
    return TextEmbedding(model_name=EMBED_MODEL)


def embed_passages(texts: list[str]) -> np.ndarray:
    return np.array(list(embedder().passage_embed(texts)), dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    return np.array(next(iter(embedder().query_embed(text))), dtype=np.float32)


def collection_name(words: int, overlap: int) -> str:
    return f"chunks_w{words}_o{overlap}"


def chroma_client() -> chromadb.ClientAPI:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(INDEX_DIR / "chroma"))


def build_index(words: int = DEFAULT_CHUNK_WORDS, overlap: int = DEFAULT_OVERLAP_WORDS) -> int:
    chunks: list[Chunk] = load_chunks(words, overlap)
    client = chroma_client()
    name = collection_name(words, overlap)
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    col = client.create_collection(name, metadata={"hnsw:space": "cosine", "embed_model": EMBED_MODEL})
    vectors = embed_passages([c.text for c in chunks])
    batch = 256
    for i in range(0, len(chunks), batch):
        part = chunks[i : i + batch]
        col.add(
            ids=[c.chunk_id for c in part],
            embeddings=vectors[i : i + batch].tolist(),
            documents=[c.text for c in part],
            metadatas=[{"doc_id": c.doc_id, "page_start": c.page_start, "page_end": c.page_end} for c in part],
        )
    return len(chunks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", type=int, default=DEFAULT_CHUNK_WORDS)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP_WORDS)
    args = parser.parse_args(argv)
    n = build_index(args.words, args.overlap)
    print(f"indexed {n} chunks into collection {collection_name(args.words, args.overlap)} ({EMBED_MODEL})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
