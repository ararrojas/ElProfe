# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    EMBEDDING_CACHE_DIR=/models
WORKDIR /app

# Dependencies first (cached layer): install the pinned deps from pyproject without the code.
COPY pyproject.toml README.md ./
RUN mkdir -p src/profe && touch src/profe/__init__.py \
    && pip install . \
    && pip uninstall -y profe \
    && rm -rf build src

COPY src ./src
RUN pip install --no-deps .

# Bake the ONNX embedding/rerank models into the image: no download at startup, works offline.
RUN python -c "from profe.config import get_settings; from profe.rag.retriever import build_embedder; build_embedder(get_settings())"

COPY data ./data
RUN useradd --create-home --uid 1000 app && chown -R app /app /models
USER app

EXPOSE 8080
HEALTHCHECK --interval=30s --start-period=60s --start-interval=3s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')" || exit 1
CMD ["uvicorn", "profe.api.main:app", "--host", "0.0.0.0", "--port", "8080"]
