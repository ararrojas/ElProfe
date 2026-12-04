"""Assemble the agent graph.

START → memory → profile ─┬─(chat)──► supervisor ─┬─► coach ───────┐
                          │                       ├─► nutrition ───┼─► supervisor (loop)
                          │                       ├─► plan_editor ─┘
                          │                       ├─► ask_profile ──► guardrail → END
                          │                       └─► synthesizer ──► guardrail → END
                          └─(survey)─► plan_nutrition ┐ (parallel)
                                       plan_training ─┴─► plan_finalize → guardrail → END
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy

from fitcoach.agents.guardrail import make_guardrail_node
from fitcoach.agents.planner import (
    make_plan_editor_node,
    make_plan_finalize_node,
    make_plan_nutrition_node,
    make_plan_training_node,
)
from fitcoach.agents.profile import make_profile_node
from fitcoach.agents.specialists import make_coach_node, make_nutrition_node
from fitcoach.agents.supervisor import make_supervisor_node, route_from_supervisor
from fitcoach.agents.synthesizer import make_ask_profile_node, make_synthesizer_node
from fitcoach.config import Settings
from fitcoach.graph.memory import Summarizer, compact, llm_summarizer
from fitcoach.graph.state import FitCoachState
from fitcoach.llm import is_transient_llm_error
from fitcoach.rag.retriever import HybridRetriever
from fitcoach.tools.knowledge import knowledge_tools
from fitcoach.tools.nutrition import nutrition_tools
from fitcoach.tools.training import training_tools


def route_from_profile(state: FitCoachState) -> list[str]:
    if state.get("mode") == "build_plan":
        return ["plan_nutrition", "plan_training"]  # fan-out: both run concurrently
    return ["supervisor"]


type FitCoachGraph = CompiledStateGraph[FitCoachState, Any, FitCoachState, FitCoachState]


def build_graph(
    llm: BaseChatModel,
    retriever: HybridRetriever,
    checkpointer: BaseCheckpointSaver[Any] | None,
    settings: Settings,
    summarizer: Summarizer | None = None,
) -> FitCoachGraph:
    summarize = summarizer or llm_summarizer(llm)

    async def memory(state: FitCoachState) -> dict[str, Any]:
        return await compact(
            state, summarize, settings.memory_max_messages, settings.memory_keep_turns
        )

    # Every node that calls the LLM is retried with exponential backoff when the provider
    # is overloaded (429/503...). Nodes are idempotent: they only return state updates.
    retry = RetryPolicy(
        max_attempts=settings.llm_retry_attempts,
        initial_interval=2.0,
        backoff_factor=2.0,
        retry_on=is_transient_llm_error,
    )
    builder = StateGraph(FitCoachState)
    builder.add_node("memory", memory, retry_policy=retry)
    builder.add_node("profile", make_profile_node(llm, settings), retry_policy=retry)
    builder.add_node("supervisor", make_supervisor_node(llm, settings), retry_policy=retry)
    builder.add_node(
        "coach",
        make_coach_node(llm, [*knowledge_tools(retriever), *training_tools()], settings),
        retry_policy=retry,
    )
    builder.add_node(
        "nutrition", make_nutrition_node(llm, nutrition_tools(), settings), retry_policy=retry
    )
    builder.add_node("ask_profile", make_ask_profile_node())
    builder.add_node("synthesizer", make_synthesizer_node(llm), retry_policy=retry)
    builder.add_node(
        "plan_editor", make_plan_editor_node(llm, retriever, settings), retry_policy=retry
    )
    builder.add_node(
        "plan_nutrition", make_plan_nutrition_node(llm, retriever, settings), retry_policy=retry
    )
    builder.add_node(
        "plan_training", make_plan_training_node(llm, retriever, settings), retry_policy=retry
    )
    builder.add_node("plan_finalize", make_plan_finalize_node())
    builder.add_node("guardrail", make_guardrail_node())

    builder.add_edge(START, "memory")
    builder.add_edge("memory", "profile")
    builder.add_conditional_edges(
        "profile", route_from_profile, ["supervisor", "plan_nutrition", "plan_training"]
    )
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        ["coach", "nutrition", "plan_editor", "ask_profile", "synthesizer"],
    )
    builder.add_edge("coach", "supervisor")
    builder.add_edge("nutrition", "supervisor")
    builder.add_edge("plan_editor", "supervisor")
    builder.add_edge(["plan_nutrition", "plan_training"], "plan_finalize")  # join
    builder.add_edge("plan_finalize", "guardrail")
    builder.add_edge("ask_profile", "guardrail")
    builder.add_edge("synthesizer", "guardrail")
    builder.add_edge("guardrail", END)
    return builder.compile(checkpointer=checkpointer, name="fitcoach")
