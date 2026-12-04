"""Shared state of the agent graph.

Two lifetimes live here:
- **Session** fields (`messages`, `summary`, `profile`, `macros`, `plan`) persist across turns
  through the checkpointer. This is what lets turn 2 remember turn 1 after a restart.
- **Turn** fields are reset by the profile node at the start of every turn.

Structured values are stored as plain dicts (JSON-friendly for the Redis checkpointer)
and validated with the Pydantic models in `fitcoach.domain` when read or written.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class FitCoachState(TypedDict, total=False):
    # ---- session (persisted across turns)
    messages: Annotated[list[AnyMessage], add_messages]  # only user turns + final answers
    summary: str
    profile: dict[str, Any]
    macros: dict[str, Any] | None
    plan: dict[str, Any] | None  # FitnessPlan, versioned; edited from the chat
    compactions: int

    # ---- input of each turn
    mode: Literal["chat", "build_plan"]
    intake: dict[str, Any] | None  # IntakeForm when mode == build_plan

    # ---- turn (reset at the start of each turn)
    route: list[str]
    step_count: int
    agent_calls: dict[str, int]
    next_agent: str
    instruction: str
    contributions: list[dict[str, Any]]
    invalid_fields: list[str]
    safety_flags: list[str]
    draft_answer: str
    final_answer: str
    plan_changed: bool
    draft_nutrition: dict[str, Any] | None  # written by the parallel plan nodes
    draft_training: dict[str, Any] | None


TURN_RESET: dict[str, Any] = {
    "route": [],
    "step_count": 0,
    "agent_calls": {},
    "next_agent": "",
    "instruction": "",
    "contributions": [],
    "invalid_fields": [],
    "safety_flags": [],
    "draft_answer": "",
    "final_answer": "",
    "plan_changed": False,
}
