FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ICHRAG_ROOT=/app ICHRAG_DATA=/app/data

COPY pyproject.toml README.md sources.yaml ./
COPY src ./src
RUN pip install --no-cache-dir .

# Bake the index into the image: downloads the public guidance PDFs and the embedding model at build time.
RUN python -m ichrag.download \
 && python -m ichrag.ingest \
 && python -m ichrag.index

EXPOSE 8000
# Pass ANTHROPIC_API_KEY at run time for /ask; /search works without it.
CMD ["uvicorn", "ichrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
