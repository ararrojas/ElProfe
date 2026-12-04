"""Pydantic contracts of the HTTP API (every request and response is typed)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from fitcoach.domain import FitnessPlan, MacroResult, Source, UserProfile

SessionId = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$", examples=["user-123"])


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    session_id: str = SessionId
    message: str = Field(
        min_length=1, max_length=2000, examples=["How do I squat without rounding my back?"]
    )


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    route: list[str] = Field(description="Nodes chosen by the supervisor this turn, in order.")
    sources: list[Source] = Field(default_factory=list)
    macros: MacroResult | None = None
    profile: UserProfile
    safety_flags: list[str] = Field(default_factory=list)
    plan: FitnessPlan | None = Field(None, description="The session's current plan, if any.")
    plan_changed: bool = Field(False, description="True if this turn created or edited it.")
    trace_url: str | None = Field(None, description="Phoenix sessions page, when tracing is on.")


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    summary: str | None
    messages: list[HistoryMessage]


class ProfileResponse(BaseModel):
    session_id: str
    profile: UserProfile
    macros: MacroResult | None


class PlanResponse(BaseModel):
    session_id: str
    plan: FitnessPlan | None
    profile: UserProfile


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["ready", "degraded"]
    checks: dict[str, bool]
    llm_model: str
    tracing: str


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None


class StreamEvent(BaseModel):
    """One Server-Sent Event of `/v1/chat/stream`."""

    event: Literal["route", "token", "done", "error"]
    data: dict[str, object]
