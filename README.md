# ICH/FDA Statistics Guidance Assistant

Retrieval-augmented Q&A over the regulatory guidance that clinical-trial statisticians use every day — ICH E9, the ICH E9(R1) estimands addendum, and four FDA guidances (covariate adjustment, multiple endpoints, adaptive designs, non-inferiority) — with a **retrieval evaluation harness** that measures which search method actually finds the right page.

```
$ python -m ichrag.answer "What is an intercurrent event?"
```

prints a short answer with numbered citations, each pointing to a document and page.

## What it does

| Piece | How |
|---|---|
| Ingestion | Parses 6 public PDFs (195 pages) with `pypdf`, cleans the text, and splits it into overlapping word windows that remember their page range |
| Keyword search | BM25 (`rank-bm25`) |
| Vector search | Local embeddings (`BAAI/bge-small-en-v1.5` via `fastembed`, ONNX) stored in a **Chroma** vector database |
| Hybrid search | Reciprocal rank fusion of the BM25 and vector rankings |
| Answers | Claude API (`claude-opus-5-5`); each retrieved chunk is sent as a document with **citations enabled**, so every claim links back to an exact excerpt and page. The prompt makes the model say so when the excerpts don't answer the question |
| Interfaces | CLI, **FastAPI** service (`/search`, `/ask`), and an **MCP server** (`search_guidance`, `ask_guidance`) usable from Claude Code, Claude Desktop, or any MCP client |
| Packaging | Dockerfile (index baked into the image), GitHub Actions running the unit tests |

## Retrieval evaluation

44 questions, each labelled with the document and page(s) that answer it. A retrieved chunk counts as a hit when it comes from that document and its page span covers a gold page. 95% confidence intervals come from a percentile bootstrap over questions (2,000 resamples); method comparisons use paired bootstrap differences. Everything runs offline: `python eval/run_eval.py`.

| Method, chunk size | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| BM25, 250 words | 0.61 (0.48–0.75) | 0.82 (0.70–0.93) | 0.86 (0.75–0.95) | 0.72 (0.60–0.82) |
| Vector, 250 words | 0.45 (0.32–0.59) | 0.77 (0.66–0.89) | 0.86 (0.75–0.95) | 0.63 (0.53–0.74) |
| **Hybrid, 250 words** | 0.59 (0.45–0.73) | 0.82 (0.70–0.93) | **0.89 (0.77–0.98)** | 0.72 (0.61–0.82) |
| BM25, 500 words | 0.64 (0.50–0.77) | 0.84 (0.73–0.93) | 0.89 (0.77–0.98) | 0.74 (0.64–0.84) |
| Vector, 500 words | 0.43 (0.30–0.57) | 0.73 (0.59–0.86) | 0.91 (0.82–0.98) | 0.61 (0.51–0.72) |
| Hybrid, 500 words | 0.59 (0.45–0.73) | 0.80 (0.68–0.91) | 0.86 (0.75–0.95) | 0.73 (0.63–0.82) |

**What the numbers say**

- On this corpus, plain **BM25 is a strong baseline**: regulatory text reuses exact terms ("constancy assumption", "intercurrent event"), which keyword search rewards.
- The small embedding model puts the right page first less often: vector search trails BM25 on MRR by 0.13 (95% CI 0.03 to 0.23) at 500-word chunks.
- Hybrid search recovers BM25's ranking quality, but **none of the hybrid-vs-BM25 differences is distinguishable from zero** with 44 questions. The default (hybrid, 250 words) is chosen for robustness, not because it measurably wins.
- Full table with paired differences: [`eval/results/retrieval_report.md`](eval/results/retrieval_report.md).

**Limitations.** The questions were written by one person who had read the source pages, so their wording may overlap the text more than real users' questions would, which favours BM25. Relevance is judged at page level. 44 questions give wide intervals; a larger, independently written question set would sharpen the comparison.

**Answer quality.** `python eval/run_answer_eval.py` scores end-to-end answers: whether a cited excerpt covers a gold page (computed locally) and whether the answer responds to the question and is supported by its citations (LLM judge with structured JSON output). It calls the Claude API, about two calls per question. No answer-quality numbers are reported here yet.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m ichrag.download          # fetch the 6 public guidance PDFs
python -m ichrag.ingest            # chunk (default 250 words, 50 overlap)
python -m ichrag.index             # embed + store in Chroma
python eval/run_eval.py            # offline retrieval evaluation
pytest -q                          # unit tests

export ANTHROPIC_API_KEY=...       # needed only for answers
python -m ichrag.answer "How does the Holm procedure differ from Bonferroni?"
uvicorn ichrag.api:app --port 8000 # GET /search?q=...  POST /ask {"question": "..."}
```

Docker:

```bash
docker build -t ich-stats-rag .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY ich-stats-rag
```

MCP (Claude Code):

```bash
claude mcp add ich-guidance -- /path/to/.venv/bin/python -m ichrag.mcp_server
```

## Layout

```
src/ichrag/   download.py  ingest.py  index.py  retrieve.py  answer.py  api.py  mcp_server.py  metrics.py
eval/         questions.jsonl  run_eval.py  run_answer_eval.py  results/
tests/        offline unit tests (chunking, fusion, metrics, bootstrap)
sources.yaml  the indexed documents and where they come from
```

## Next steps

- Add a cross-encoder reranker over the hybrid candidates and test whether it lifts Hit@1.
- Grow the question set with questions written by people who have not read the pages.
- Run and hand-check the answer-quality evaluation.

## Notes

- The guidance documents are public and are downloaded from ich.org and fda.gov at build time; they are not redistributed here. This project is a study aid, not regulatory advice.
- Built with Claude Code as a coding assistant.
