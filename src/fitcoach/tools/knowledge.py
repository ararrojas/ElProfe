"""RAG as a tool: the coach agent decides when and how to search the knowledge base."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from fitcoach.rag.corpus import Category, Level
from fitcoach.rag.retriever import HybridRetriever, RetrievedChunk, SearchFilters


class KnowledgeQuery(BaseModel):
    query: str = Field(min_length=3, max_length=300, description="What to look up, in English.")
    category: Category | None = Field(
        None,
        description=(
            "Optional filter: technique (how to perform a lift), training (reps, rest, "
            "progression), routines (weekly programs), nutrition, safety (pain, warm-up), "
            "recipes (FitCoach cookbook: ingredients, steps, macros per serving)."
        ),
    )
    level: Level | None = Field(None, description="Optional filter by the user's level.")
    exercise: str | None = Field(
        None, description="Optional exact exercise id, e.g. squat, deadlift, bench_press."
    )


class KnowledgeResult(BaseModel):
    results: list[RetrievedChunk]


def knowledge_tools(retriever: HybridRetriever) -> list[BaseTool]:
    async def search_knowledge(**kwargs: Any) -> dict[str, Any]:
        q = KnowledgeQuery.model_validate(kwargs)
        filters = SearchFilters(category=q.category, level=q.level, exercise=q.exercise)
        hits = await retriever.search(q.query, filters)
        if not hits and (q.category or q.level or q.exercise):
            hits = await retriever.search(q.query)  # filters too strict: retry unfiltered
        return KnowledgeResult(results=hits).model_dump()

    return [
        StructuredTool.from_function(
            coroutine=search_knowledge,
            name="search_knowledge",
            description=(
                "Search the curated gym & nutrition knowledge base (exercise technique, "
                "training principles, routines, protein sources, safety). Returns passages "
                "with file and section to cite."
            ),
            args_schema=KnowledgeQuery,
        )
    ]
