from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from qdrant_client import AsyncQdrantClient

from fitcoach.config import Settings
from fitcoach.rag.corpus import load_corpus
from fitcoach.rag.embeddings import HashEmbedder
from fitcoach.rag.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE = ROOT / "data" / "knowledge"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        checkpointer="memory",
        qdrant_url=None,
        knowledge_dir=KNOWLEDGE,
        phoenix_collector_endpoint=None,
        rate_limit_per_minute=0,
    )


@pytest.fixture
async def retriever() -> AsyncIterator[HybridRetriever]:
    """Real hybrid retriever on an in-memory Qdrant with a deterministic offline embedder."""
    client = AsyncQdrantClient(location=":memory:")
    r = HybridRetriever(client, HashEmbedder(), "test_kb", prefetch_k=20, top_k=4)
    await r.recreate_collection()
    await r.index(load_corpus(KNOWLEDGE))
    yield r
    await client.close()
