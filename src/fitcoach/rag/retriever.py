"""Hybrid retriever on Qdrant: dense + BM25 sparse → RRF fusion → optional cross-encoder rerank.

Metadata filters (category, level, exercise) narrow the search *before* scoring, so a
beginner asking about routines never gets the advanced 6-day split.
"""

from __future__ import annotations

import asyncio
import logging
import uuid

from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient, models

from fitcoach.config import Settings
from fitcoach.rag.corpus import Category, Chunk, Level
from fitcoach.rag.embeddings import Embedder, FastEmbedder

log = logging.getLogger(__name__)

DENSE, SPARSE = "dense", "bm25"


class SearchFilters(BaseModel):
    category: Category | None = None
    level: Level | None = None
    exercise: str | None = None


class RetrievedChunk(BaseModel):
    file: str
    section: str
    title: str
    category: str
    text: str
    score: float = Field(description="Rerank score if available, else fused RRF score.")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def build_client(settings: Settings) -> AsyncQdrantClient:
    if settings.qdrant_url:
        return AsyncQdrantClient(url=settings.qdrant_url)
    return AsyncQdrantClient(path=str(settings.qdrant_path))


def build_embedder(settings: Settings) -> FastEmbedder:
    return FastEmbedder(
        settings.dense_model,
        settings.sparse_model,
        settings.rerank_model,
        settings.embedding_cache_dir,
    )


class HybridRetriever:
    def __init__(
        self,
        client: AsyncQdrantClient,
        embedder: Embedder,
        collection: str,
        prefetch_k: int = 20,
        top_k: int = 4,
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.collection = collection
        self.prefetch_k = prefetch_k
        self.top_k = top_k

    # ------------------------------------------------------------------ indexing
    async def recreate_collection(self) -> None:
        if await self.client.collection_exists(self.collection):
            await self.client.delete_collection(self.collection)
        await self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(
                    size=self.embedder.dense_size, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field in ("category", "level", "exercises"):
            await self.client.create_payload_index(
                self.collection, field, models.PayloadSchemaType.KEYWORD
            )

    async def index(self, chunks: list[Chunk], batch_size: int = 32) -> int:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.embedding_text() for c in batch]
            dense, sparse = await asyncio.gather(
                self.embedder.dense(texts), self.embedder.sparse(texts)
            )
            points = [
                models.PointStruct(
                    id=point_id(chunk.id),
                    vector={
                        DENSE: d,
                        SPARSE: models.SparseVector(indices=s.indices, values=s.values),
                    },
                    payload=chunk.payload(),
                )
                for chunk, d, s in zip(batch, dense, sparse, strict=True)
            ]
            await self.client.upsert(self.collection, points=points)
        return len(chunks)

    async def is_ready(self) -> bool:
        if not await self.client.collection_exists(self.collection):
            return False
        count = await self.client.count(self.collection)
        return count.count > 0

    # ------------------------------------------------------------------ search
    @staticmethod
    def _filter(filters: SearchFilters | None) -> models.Filter | None:
        if filters is None:
            return None
        must: list[models.Condition] = []
        if filters.category:
            must.append(
                models.FieldCondition(
                    key="category", match=models.MatchValue(value=filters.category)
                )
            )
        if filters.level:
            must.append(
                models.FieldCondition(key="level", match=models.MatchValue(value=filters.level))
            )
        if filters.exercise:
            must.append(
                models.FieldCondition(
                    key="exercises", match=models.MatchValue(value=filters.exercise.lower())
                )
            )
        return models.Filter(must=must) if must else None

    async def search(
        self, query: str, filters: SearchFilters | None = None, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        k = top_k or self.top_k
        (dense,), sparse = await asyncio.gather(
            self.embedder.dense([query]), self.embedder.sparse_query(query)
        )
        qfilter = self._filter(filters)
        response = await self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=dense, using=DENSE, limit=self.prefetch_k, filter=qfilter),
                models.Prefetch(
                    query=models.SparseVector(indices=sparse.indices, values=sparse.values),
                    using=SPARSE,
                    limit=self.prefetch_k,
                    filter=qfilter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=max(k * 3, k),
            with_payload=True,
        )
        hits = [
            RetrievedChunk(
                file=str(p.payload["file"]),
                section=str(p.payload["section"]),
                title=str(p.payload["title"]),
                category=str(p.payload["category"]),
                text=str(p.payload["text"]),
                score=float(p.score),
            )
            for p in response.points
            if p.payload
        ]
        scores = await self.embedder.rerank(query, [f"{h.title}: {h.text}" for h in hits])
        if scores is not None:
            for hit, score in zip(hits, scores, strict=True):
                hit.score = score
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]
