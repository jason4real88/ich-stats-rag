"""MCP server exposing the guidance search to any MCP client (Claude Code, Claude Desktop, OpenClaw, ...).

Tools:
  search_guidance(query, k)  -> ranked excerpts with document and page numbers (no API key needed)
  ask_guidance(question, k)  -> answer with citations (needs Anthropic credentials)

Run over stdio: python -m ichrag.mcp_server
"""

from __future__ import annotations

from functools import lru_cache

from mcp.server import MCPServer

from .answer import answer
from .config import source_lookup
from .retrieve import Retriever

server = MCPServer(
    name="ich-stats-guidance",
    instructions="Search and answer questions over ICH E9, ICH E9(R1), and FDA statistics guidance documents.",
)


@lru_cache(maxsize=1)
def retriever() -> Retriever:
    return Retriever()


@server.tool()
def search_guidance(query: str, k: int = 5) -> list[dict]:
    """Search ICH/FDA clinical-trial statistics guidance and return the most relevant excerpts with page numbers."""
    k = max(1, min(k, 20))
    sources = source_lookup()
    return [
        {
            "rank": h.rank,
            "document": sources[h.chunk.doc_id]["title"],
            "pages": f"{h.chunk.page_start}-{h.chunk.page_end}",
            "text": h.chunk.text,
        }
        for h in retriever().search(query, k=k, method="hybrid")
    ]


@server.tool()
def ask_guidance(question: str, k: int = 5) -> dict:
    """Answer a question about clinical-trial statistics guidance, citing the excerpts used."""
    result = answer(question, retriever(), k=max(1, min(k, 20)))
    return {"answer": result["answer"], "sources": result["sources"], "refused": result["refused"]}


if __name__ == "__main__":
    server.run("stdio")
