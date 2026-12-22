FROM ghcr.io/astral-sh/uv:0.9.13-python3.12-bookworm-slim
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app/src

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --only-group api --no-cache
ADD --chmod=644 --checksum=sha256:d3b2a2a9d10767f850650d5a8cfa9f8e702e0c2dde3239b02860b3ee21a0675b \
    https://huggingface.co/datasets/kaengreg/sberquad-retrieval/resolve/16f9539da18c86f2a5f91e369c8ca6c2add2075f/corpus.jsonl data/raw/retrieval/corpus.jsonl
COPY src/ src/
COPY models/ models/
COPY migrations/ migrations/

USER 10001:10001
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn rag_qa_eda.api:app --host 0.0.0.0"]
