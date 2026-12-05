"""Supervisor: an LLM router wrapped in deterministic guards (ported from the M6 orchestrator).

The LLM proposes the next step with structured output; the guards guarantee termination
and safety whatever the model says:
  0. extreme-restriction requests never reach the nutrition agent,
  1. global step budget per turn (MAX_STEPS),
  2. per-agent call cap (MAX_CALLS_PER_AGENT),
  3. nutrition needs a complete profile → otherwise ask the user for the missing fields,
  4. plan_editor needs a plan → otherwise point the user to the intake survey.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from profe.agents.planner import outline
from profe.agents.profile import last_user_text
from profe.config import Settings
from profe.domain import FitnessPlan, UserProfile
from profe.graph.state import ProfeState

NextStep = Literal["coach", "nutrition", "plan_editor", "synthesizer"]


class SupervisorDecision(BaseModel):
    reasoning: str = Field(description="Why this is the next step (1-2 sentences).")
    next_agent: NextStep = Field(
        description="Who acts now. 'synthesizer' = enough information to answer the user."
    )
    instruction: str = Field(
        description="Concrete, self-contained task for that agent (it does NOT see the chat)."
    )


SUPERVISOR_PROMPT = """You are the SUPERVISOR of a fitness coaching team. Decide who acts next.

Team:
- coach: training expert. Searches the knowledge base for exercise technique, rep/rest
  schemes, progression, weekly routines and safety; can estimate a 1RM from weight × reps.
  Also searches the Profe cookbook for recipe questions when the user has no plan.
- nutrition: computes calories and macros with deterministic tools and splits them into
  meals. Every calorie or macro NUMBER must come from this agent.
- plan_editor: changes the user's saved plan (meals, foods, portions, exercises, training
  days, goal). Choose it whenever the user asks to modify, swap, add or remove something
  in their plan, or gives new data that should update it (new weight, goal, allergy,
  equipment, days per week). It regenerates the plan with the same safety checks.
  Asking for one of Profe's recipes for a meal ("give me a recipe for dinner") is a
  change: plan_editor puts a cookbook recipe, scaled to that meal's calories, in the plan.
- synthesizer: writes the final answer. Choose it when every part of the user's request
  is covered by contributions, or when the message needs no specialist (greeting,
  thanks, off-topic, or only asks for personal data).

Rules:
- The team is called Profe. "profe" in a message is the user addressing the team, not part
  of the request: route the request that follows it ("profe, swap my snack" = a change).
- A request with several parts (e.g. "how much should I eat AND how should I train")
  needs BOTH specialists, one after the other.
- Do not repeat work already present in the contributions.
- Questions ABOUT the plan ("why squats on day 1?") go to coach/nutrition or straight
  to the synthesizer, not plan_editor; plan_editor is only for changes.
- Instructions must be specific and self-contained; include the relevant profile data.
- Steps left in this turn: {remaining}."""


def format_contributions(state: ProfeState) -> str:
    items = state.get("contributions", [])
    if not items:
        return "none yet"
    return "\n".join(f"- [{c['agent']}] {c['content'][:600]}" for c in items)


def make_supervisor_node(llm: BaseChatModel, settings: Settings) -> Any:
    router = llm.with_structured_output(SupervisorDecision)

    async def supervisor(state: ProfeState) -> dict[str, Any]:
        step = state.get("step_count", 0) + 1
        calls = dict(state.get("agent_calls", {}))
        profile = UserProfile.model_validate(state.get("profile") or {})
        flags = state.get("safety_flags", [])

        if "extreme_restriction" in flags:  # guard 0
            decision = SupervisorDecision(
                reasoning="Guard: extreme restriction request; no plan is generated.",
                next_agent="synthesizer",
                instruction="Decline the extreme plan, explain the risks, suggest a dietitian.",
            )
        elif step > settings.max_steps:  # guard 1
            decision = SupervisorDecision(
                reasoning=f"Guard: {settings.max_steps}-step budget exhausted.",
                next_agent="synthesizer",
                instruction="Answer with the information available and state any gaps.",
            )
        else:
            plan_raw = state.get("plan")
            plan_text = outline(FitnessPlan.model_validate(plan_raw)) if plan_raw else "none yet"
            context = (
                f"User message: {last_user_text(state)}\n"
                f"Conversation summary: {state.get('summary') or 'none'}\n"
                f"User profile: {profile.describe()}\n"
                f"Stored macros: {json.dumps(state.get('macros') or 'none')}\n"
                f"Saved plan: {plan_text}\n"
                f"Calls this turn: {calls or 'none'}\n"
                f"Contributions this turn:\n{format_contributions(state)}"
            )
            raw = await router.ainvoke(
                [
                    SystemMessage(
                        SUPERVISOR_PROMPT.format(remaining=settings.max_steps - step + 1)
                    ),
                    HumanMessage(context),
                ]
            )
            decision = (
                raw
                if isinstance(raw, SupervisorDecision)
                else SupervisorDecision.model_validate(raw)
            )
            nxt = decision.next_agent
            if (
                nxt != "synthesizer" and calls.get(nxt, 0) >= settings.max_calls_per_agent
            ):  # guard 2
                decision = SupervisorDecision(
                    reasoning=f"Guard: '{nxt}' reached {settings.max_calls_per_agent} calls.",
                    next_agent="synthesizer",
                    instruction="Answer with the information available.",
                )
            elif nxt == "plan_editor" and not state.get("plan"):  # guard 4
                decision = SupervisorDecision(
                    reasoning="Guard: there is no plan to edit yet.",
                    next_agent="synthesizer",
                    instruction=(
                        "Tell the user they don't have a plan yet: the intake survey "
                        "(Build my plan) creates one, and then they can ask for changes here."
                    ),
                )
            elif nxt == "nutrition" and profile.missing_for_macros():  # guard 3
                return {
                    "next_agent": "ask_profile",
                    "instruction": "",
                    "step_count": step,
                    "route": [*state.get("route", []), "ask_profile"],
                }

        if decision.next_agent != "synthesizer":
            calls[decision.next_agent] = calls.get(decision.next_agent, 0) + 1
        return {
            "next_agent": decision.next_agent,
            "instruction": decision.instruction,
            "step_count": step,
            "agent_calls": calls,
            "route": [*state.get("route", []), decision.next_agent],
        }

    return supervisor


def route_from_supervisor(state: ProfeState) -> str:
    return state.get("next_agent") or "synthesizer"
