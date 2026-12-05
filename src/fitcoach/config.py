"""Typed settings. Every knob comes from the environment (or `.env`): nothing is hard-coded."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ------------------------------------------------------------------ LLM
    llm_model: str = Field(
        "google_genai:gemini-3.5-flash-lite",
        description='init_chat_model id, "provider:model" (e.g. anthropic:claude-haiku-5-5).',
    )
    llm_temperature: float = Field(0.0, ge=0.0, le=2.0)
    llm_timeout_s: float = Field(60.0, gt=0)
    llm_max_retries: int = Field(4, ge=0, le=10)
    llm_retry_attempts: int = Field(
        4, ge=1, le=8, description="Graph-level attempts per LLM node on 429/5xx overload."
    )
    llm_rpm: float = Field(0.0, ge=0.0, description="Requests per minute limit; 0 = unlimited.")

    # ------------------------------------------------------------------ Graph
    max_steps: int = Field(6, ge=1, le=20, description="Supervisor hops per turn.")
    max_calls_per_agent: int = Field(2, ge=1, le=5)
    specialist_max_iterations: int = Field(4, ge=1, le=10)
    recursion_limit: int = Field(40, ge=10, le=200)
    memory_max_messages: int = Field(20, ge=4, description="Compact history above this size.")
    memory_keep_turns: int = Field(4, ge=1)
    plan_max_attempts: int = Field(
        2, ge=1, le=4, description="Drafts per plan section before deterministic repair."
    )

    # ------------------------------------------------------------------ Persistence
    checkpointer: Literal["redis", "memory"] = "redis"
    redis_url: str = "redis://localhost:6380/0"
    checkpoint_ttl_min: int = Field(60 * 24 * 7, ge=1)

    # ------------------------------------------------------------------ RAG
    qdrant_url: str | None = Field(
        "http://localhost:6333", description="Empty → embedded local Qdrant at qdrant_path."
    )
    qdrant_path: Path = Path(".qdrant")
    qdrant_collection: str = "fitcoach_knowledge"
    knowledge_dir: Path = Path("data/knowledge")
    recipes_dir: Path = Path("data/recipes")
    ingredients_file: Path = Path("data/ingredients.yaml")
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str | None = "Xenova/ms-marco-MiniLM-L-6-v2"
    embedding_cache_dir: Path | None = None
    rag_prefetch_k: int = Field(20, ge=1, le=100)
    rag_top_k: int = Field(4, ge=1, le=20)

    # ------------------------------------------------------------------ Safety
    min_kcal_female: int = 1200
    min_kcal_male: int = 1500

    # ------------------------------------------------------------------ API
    cors_origins: list[str] = ["http://localhost:3000"]
    rate_limit_per_minute: int = Field(30, ge=0, description="Per session; 0 = disabled.")

    # ------------------------------------------------------------------ Observability
    phoenix_collector_endpoint: str | None = None
    phoenix_project_name: str = "fitcoach"
    phoenix_ui_url: str = "http://localhost:6006"
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
