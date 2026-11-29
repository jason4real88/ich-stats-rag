"""HTTP API.

Run: uvicorn ichrag.api:app --port 8000
  GET  /health
  GET  /search?q=...&k=5&method=hybrid   (retrieval only, no API key needed)
  POST /ask    {"question": "...", "k": 5}  (retrieval + Claude answer with citations)
"""

from __future__ import annotations

from functools import lru_cache

import anthropic
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import __version__
from .answer import answer
from .config import DEFAULT_TOP_K
from .retrieve import METHODS, Retriever

app = FastAPI(title="ICH/FDA Statistics Guidance Q&A", version=__version__)


@lru_cache(maxsize=1)
def retriever() -> Retriever:
    return Retriever()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(DEFAULT_TOP_K, ge=1, le=20)
    method: str = "hybrid"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(retriever().chunks)}


@app.get("/search")
def search(q: str = Query(min_length=3), k: int = Query(DEFAULT_TOP_K, ge=1, le=20), method: str = "hybrid") -> dict:
    if method not in METHODS:
        raise HTTPException(400, f"method must be one of {METHODS}")
    hits = retriever().search(q, k=k, method=method)
    return {
        "query": q,
        "method": method,
        "results": [
            {
                "rank": h.rank,
                "score": round(h.score, 4),
                "chunk_id": h.chunk.chunk_id,
                "doc_id": h.chunk.doc_id,
                "pages": [h.chunk.page_start, h.chunk.page_end],
                "text": h.chunk.text,
            }
            for h in hits
        ],
    }


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    if req.method not in METHODS:
        raise HTTPException(400, f"method must be one of {METHODS}")
    try:
        return answer(req.question, retriever(), k=req.k, method=req.method)
    except anthropic.AuthenticationError as exc:
        raise HTTPException(503, "Anthropic credentials are not configured on the server") from exc
    except anthropic.RateLimitError as exc:
        raise HTTPException(429, "Rate limited by the model API; retry shortly") from exc
    except anthropic.APIConnectionError as exc:
        raise HTTPException(502, "Could not reach the model API") from exc
