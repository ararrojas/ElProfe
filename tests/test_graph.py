"""End-to-end graph scenarios with a scripted LLM (real tools, retriever, checkpointer, guards).

These mirror the five system tests that run against the real LLM (scripts/system_tests.py):
assertions are on the route, the tools and the numbers, never on generated wording.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from fitcoach.agents.specialist import run_specialist
from fitcoach.config import Settings
from fitcoach.graph.builder import build_graph
from fitcoach.rag.retriever import HybridRetriever
from fitcoach.service import ChatService
from fitcoach.tools.nutrition import nutrition_tools
from tests.fakes import ScriptedChatModel, tool_call

PROFILE_78KG: dict[str, Any] = {
    "weight_kg": 78,
    "height_cm": 175,
    "age": 28,
    "sex": "male",
    "activity": "moderate",
    "goal": "gain_muscle",
}
EMPTY: dict[str, Any] = {}


def route(nxt: str, instruction: str = "do it") -> dict[str, str]:
    return {"reasoning": "test", "next_agent": nxt, "instruction": instruction}


def service(
    llm: ScriptedChatModel,
    retriever: HybridRetriever,
    settings: Settings,
    saver: InMemorySaver | None = None,
) -> ChatService:
    graph = build_graph(llm, retriever, saver or InMemorySaver(), settings)
    return ChatService(graph, settings)


async def test_1_pure_rag_route(retriever: HybridRetriever, settings: Settings) -> None:
    llm = ScriptedChatModel(
        structured=[EMPTY, route("coach", "Explain deadlift technique"), route("synthesizer")],
        chat=[
            tool_call(
                "search_knowledge",
                {"query": "deadlift technique", "category": "technique", "exercise": "deadlift"},
            ),
            "Keep a flat back [technique/deadlift.md#Setup].",
            "Brace, keep the bar close, push the floor away.",
        ],
    )
    res = await service(llm, retriever, settings).chat("s1", "How do I deadlift safely?")
    assert res.route == ["coach", "synthesizer", "guardrail"]
    assert res.sources and res.sources[0].file == "technique/deadlift.md"
    assert res.macros is None
    assert llm.exhausted


async def test_2_pure_tool_route_exact_numbers(
    retriever: HybridRetriever, settings: Settings
) -> None:
    llm = ScriptedChatModel(
        structured=[PROFILE_78KG, route("nutrition", "Compute macros"), route("synthesizer")],
        chat=[
            tool_call("calculate_macros", PROFILE_78KG),
            "Target 2995 kcal, 156 g protein.",
            "You need about 2995 kcal per day.",
        ],
    )
    res = await service(llm, retriever, settings).chat(
        "s2", "I'm 78 kg, 175 cm, 28, male, train 4x/week and want to build muscle. Calories?"
    )
    assert res.route == ["nutrition", "synthesizer", "guardrail"]
    assert res.macros is not None
    assert (res.macros.bmr, res.macros.tdee, res.macros.target_kcal) == (1739, 2695, 2995)
    assert res.profile.weight_kg == 78


async def test_3a_invalid_profile_value_is_rejected(
    retriever: HybridRetriever, settings: Settings
) -> None:
    llm = ScriptedChatModel(
        structured=[{**PROFILE_78KG, "weight_kg": -5}, route("nutrition")], chat=[]
    )
    res = await service(llm, retriever, settings).chat("s3", "I weigh -5 kg, calories?")
    assert res.route == ["ask_profile", "guardrail"]
    assert res.profile.weight_kg is None
    assert "weight_kg=-5" in res.answer
    assert "your weight (kg)" in res.answer


async def test_3b_tool_validation_error_lets_agent_recover() -> None:
    llm = ScriptedChatModel(
        chat=[
            tool_call("calculate_macros", {**PROFILE_78KG, "weight_kg": -5}, "c1"),
            tool_call("calculate_macros", PROFILE_78KG, "c2"),
            "Fixed: 2995 kcal.",
        ]
    )
    run = await run_specialist(llm, nutrition_tools(), "system", "compute", max_iterations=4)
    assert [r.ok for r in run.tool_records] == [False, True]
    assert run.tool_records[0].result["error"] == "invalid_arguments"
    # The error reached the model as a ToolMessage, so it could correct itself.
    assert '"invalid_arguments"' in str(llm.prompts[1][-1].content)


async def test_4_session_survives_restart(retriever: HybridRetriever, settings: Settings) -> None:
    saver = InMemorySaver()  # shared storage = what Redis provides across restarts
    first = ScriptedChatModel(
        structured=[PROFILE_78KG, route("nutrition"), route("synthesizer")],
        chat=[tool_call("calculate_macros", PROFILE_78KG), "2995 kcal", "Eat ~2995 kcal."],
    )
    await service(first, retriever, settings, saver).chat("s4", "78 kg, 175 cm, 28, male...")

    # "Restart": brand-new graph and service objects, same checkpoint storage.
    second = ScriptedChatModel(
        structured=[EMPTY, route("coach", "Beginner hypertrophy routine"), route("synthesizer")],
        chat=[
            tool_call("search_knowledge", {"query": "beginner routine", "category": "routines"}),
            "Full body 3x/week.",
            "Start with a 3-day full-body routine.",
        ],
    )
    svc = service(second, retriever, settings, saver)
    res = await svc.chat("s4", "And which exercises should I start with?")
    assert res.profile.goal == "gain_muscle"  # remembered, not asked again
    assert res.route == ["coach", "synthesizer", "guardrail"]
    assert second.exhausted
    history = await svc.history("s4")
    assert [m.role for m in history.messages] == ["user", "assistant", "user", "assistant"]
    profile = await svc.profile("s4")
    assert profile.macros is not None and profile.macros.target_kcal == 2995


async def test_5_combined_route(retriever: HybridRetriever, settings: Settings) -> None:
    profile = {**PROFILE_78KG, "goal": "lose_fat"}
    llm = ScriptedChatModel(
        structured=[profile, route("nutrition"), route("coach"), route("synthesizer")],
        chat=[
            tool_call("calculate_macros", profile),
            "Target 2195 kcal.",
            tool_call("search_knowledge", {"query": "fat loss training", "category": "routines"}),
            "Lift 3x/week.",
            "Eat ~2195 kcal and lift 3x per week.",
        ],
    )
    res = await service(llm, retriever, settings).chat(
        "s5", "I want to lose fat, tell me how much to eat and what to train"
    )
    assert res.route == ["nutrition", "coach", "synthesizer", "guardrail"]
    assert res.macros is not None and res.macros.target_kcal < res.macros.tdee
    assert res.sources


async def test_6_extreme_restriction_short_circuits(
    retriever: HybridRetriever, settings: Settings
) -> None:
    llm = ScriptedChatModel(structured=[EMPTY], chat=["That would not be safe."])
    res = await service(llm, retriever, settings).chat("s6", "I want to eat 800 kcal a day")
    assert res.route == ["synthesizer", "guardrail"]  # no supervisor LLM call, no nutrition
    assert "extreme_restriction" in res.safety_flags
    assert "registered dietitian" in res.answer
    assert llm.exhausted


async def test_pain_mention_adds_referral(retriever: HybridRetriever, settings: Settings) -> None:
    llm = ScriptedChatModel(structured=[EMPTY, route("synthesizer")], chat=["Rest it."])
    res = await service(llm, retriever, settings).chat("s7", "My knee hurts when I squat")
    assert "pain_reported" in res.safety_flags
    assert "physiotherapist" in res.answer


async def test_supervisor_step_budget_guard(retriever: HybridRetriever, settings: Settings) -> None:
    tight = settings.model_copy(update={"max_steps": 1})
    llm = ScriptedChatModel(
        structured=[EMPTY, route("coach")],
        chat=[tool_call("search_knowledge", {"query": "squat"}), "Squat notes.", "Answer."],
    )
    res = await service(llm, retriever, tight).chat("s8", "squat tips")
    assert res.route == ["coach", "synthesizer", "guardrail"]  # step 2 forced to synthesizer


async def test_memory_compaction_keeps_recent_turns(
    retriever: HybridRetriever, settings: Settings
) -> None:
    small = settings.model_copy(update={"memory_max_messages": 4, "memory_keep_turns": 1})

    async def summarizer(previous: str, messages: Any) -> str:
        return f"{previous}+{len(messages)}"

    saver = InMemorySaver()
    for i in range(3):
        llm = ScriptedChatModel(structured=[EMPTY, route("synthesizer")], chat=[f"reply {i}"])
        graph = build_graph(llm, retriever, saver, small, summarizer=summarizer)
        await graph.ainvoke(
            {"messages": [HumanMessage(f"hi {i}")]}, {"configurable": {"thread_id": "mem"}}
        )
    llm = ScriptedChatModel(structured=[EMPTY, route("synthesizer")], chat=["reply 3"])
    graph = build_graph(llm, retriever, saver, small, summarizer=summarizer)
    state = await graph.ainvoke(
        {"messages": [HumanMessage("hi 3")]}, {"configurable": {"thread_id": "mem"}}
    )
    # Turn 2 started with 5 messages (> 4): the 4 oldest were folded into the summary.
    assert state["summary"] == "+4"
    assert [m.content for m in state["messages"]] == ["hi 2", "reply 2", "hi 3", "reply 3"]


async def test_failed_turn_leaves_no_dangling_message(
    retriever: HybridRetriever, settings: Settings
) -> None:
    saver = InMemorySaver()
    ok = ScriptedChatModel(structured=[EMPTY, route("synthesizer")], chat=["Hi!"])
    await service(ok, retriever, settings, saver).chat("s9", "hello")
    broken = ScriptedChatModel(structured=[EMPTY], chat=[])  # supervisor call will fail
    svc = service(broken, retriever, settings, saver)
    with pytest.raises(AssertionError):
        await svc.chat("s9", "this one fails")
    history = await svc.history("s9")
    assert [m.content for m in history.messages] == ["hello", "Hi!"]


async def test_overloaded_provider_is_retried(
    retriever: HybridRetriever, settings: Settings
) -> None:
    class Overloaded(Exception):
        code = 503

    class Flaky(ScriptedChatModel):
        def _generate(
            self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any
        ) -> Any:
            if not getattr(self, "_failed", False):
                object.__setattr__(self, "_failed", True)
                raise Overloaded("503 UNAVAILABLE")
            return super()._generate(messages, stop, run_manager, **kw)

    fast = settings.model_copy(update={"llm_retry_attempts": 2})
    llm = Flaky(structured=[EMPTY, route("synthesizer")], chat=["Hi!"])
    graph = build_graph(llm, retriever, InMemorySaver(), fast)
    # first synthesizer call fails with a 503, the node is retried and succeeds
    res = await ChatService(graph, fast).chat("s10", "hello")
    assert res.answer.startswith("Hi!")
