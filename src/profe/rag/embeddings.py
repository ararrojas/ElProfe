"""Embedding back-ends.

`FastEmbedder` runs ONNX models locally (no API key): a dense model for semantics, BM25
sparse vectors for exact terms ("RPE", "Romanian deadlift") and an optional cross-encoder
reranker. fastembed is CPU-bound and synchronous, so every call goes through
`asyncio.to_thread` to keep the event loop free.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]


class Embedder(Protocol):
    dense_size: int

    async def dense(self, texts: list[str]) -> list[list[float]]: ...
    async def sparse(self, texts: list[str]) -> list[SparseVec]: ...
    async def sparse_query(self, text: str) -> SparseVec: ...
    async def rerank(self, query: str, texts: list[str]) -> list[float] | None: ...


class FastEmbedder:
    def __init__(
        self,
        dense_model: str,
        sparse_model: str,
        rerank_model: str | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        from fastembed import SparseTextEmbedding, TextEmbedding

        cache = str(cache_dir) if cache_dir else None
        self._dense = TextEmbedding(dense_model, cache_dir=cache)
        self._sparse = SparseTextEmbedding(sparse_model, cache_dir=cache)
        self._reranker = None
        if rerank_model:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._reranker = TextCrossEncoder(rerank_model, cache_dir=cache)
        self.dense_size = len(next(iter(self._dense.embed(["probe"]))))

    async def dense(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(lambda: [v.tolist() for v in self._dense.embed(texts)])

    async def sparse(self, texts: list[str]) -> list[SparseVec]:
        def run() -> list[SparseVec]:
            return [
                SparseVec(e.indices.tolist(), e.values.tolist()) for e in self._sparse.embed(texts)
            ]

        return await asyncio.to_thread(run)

    async def sparse_query(self, text: str) -> SparseVec:
        def run() -> SparseVec:
            e = next(iter(self._sparse.query_embed(text)))
            return SparseVec(e.indices.tolist(), e.values.tolist())

        return await asyncio.to_thread(run)

    async def rerank(self, query: str, texts: list[str]) -> list[float] | None:
        reranker = self._reranker
        if reranker is None or not texts:
            return None
        return await asyncio.to_thread(lambda: [float(s) for s in reranker.rerank(query, texts)])


_WORD = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Deterministic, dependency-free embedder for offline tests (bag of hashed words)."""

    dense_size = 64

    @staticmethod
    def _bucket(word: str, size: int) -> int:
        return int(hashlib.md5(word.encode()).hexdigest(), 16) % size

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dense_size
        for word in _WORD.findall(text.lower()):
            vec[self._bucket(word, self.dense_size)] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _sparse(self, text: str) -> SparseVec:
        counts: dict[int, float] = {}
        for word in _WORD.findall(text.lower()):
            idx = self._bucket(word, 100_000)
            counts[idx] = counts.get(idx, 0.0) + 1.0
        return SparseVec(list(counts), list(counts.values()))

    async def dense(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    async def sparse(self, texts: list[str]) -> list[SparseVec]:
        return [self._sparse(t) for t in texts]

    async def sparse_query(self, text: str) -> SparseVec:
        return self._sparse(text)

    async def rerank(self, query: str, texts: list[str]) -> list[float] | None:
        return None
