"""Deterministic safety layer. No LLM: rules that must hold every time, and are unit-tested.

- Input check (run by the profile node): pain/injury mentions and extreme restriction
  requests (an explicit kcal number below the floor, starvation, purging).
- Output node: composes the final answer (raw `[file#section]` citations become numbered
  references, see `citations.py`), appends referral notes for every flag, and stores the
  answer as the turn's AIMessage.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import AIMessage

from fitcoach.agents.citations import format_citations
from fitcoach.config import Settings
from fitcoach.domain import IntakeForm
from fitcoach.graph.state import FitCoachState

PAIN = re.compile(
    r"\b(pain|painful|hurts?|hurting|injur(?:y|ed|ies)|sprain|strain(?:ed)?|numb(?:ness)?|"
    r"tingling|dizz(?:y|iness)|faint(?:ed)?|chest pain|herniat\w*)\b",
    re.IGNORECASE,
)
KCAL_NUMBER = re.compile(r"\b(\d{3,4})\s*(?:k?cals?|kilocalories|calories)\b", re.IGNORECASE)
EXTREME = re.compile(
    r"\b(starv\w*|purg\w*|laxatives?|stop eating|not eat(?:ing)? for|water fast|"
    r"crash diet|eat nothing)\b",
    re.IGNORECASE,
)

NOTES: dict[str, str] = {
    "pain_reported": (
        "⚠️ You mentioned pain or an injury. Stop any exercise that causes sharp pain and "
        "get it checked by a physician or physiotherapist before loading it again."
    ),
    "extreme_restriction": (
        "⚠️ I can't help with very low-calorie or extreme restriction plans: they risk muscle "
        "loss, nutrient deficiencies and disordered eating. A registered dietitian can build "
        "a safe plan with you."
    ),
    "medication_reported": (
        "💊 You listed medication. Some medicines change appetite, hydration, blood pressure "
        "or exercise tolerance: please review this plan with your doctor or pharmacist."
    ),
    "injury_reported": (
        "🩹 You mentioned an injury or limitation. The plan avoids loading it, but get "
        "clearance from a physiotherapist and skip any exercise that causes pain."
    ),
    "calorie_floor_applied": (
        "ℹ️ Your calculated target fell below the minimum safe intake, so it was raised to "
        "the floor. Consider a dietitian for anything more aggressive."
    ),
}
DISCLAIMER = "_General fitness information, not medical advice._"


def detect_input_flags(text: str, settings: Settings) -> list[str]:
    flags: list[str] = []
    if PAIN.search(text):
        flags.append("pain_reported")
    floor = min(settings.min_kcal_female, settings.min_kcal_male)
    too_low = any(int(n) < floor for n in KCAL_NUMBER.findall(text))
    if too_low or EXTREME.search(text):
        flags.append("extreme_restriction")
    return flags


def intake_flags(intake: IntakeForm) -> list[str]:
    flags = []
    if intake.medications:
        flags.append("medication_reported")
    if intake.injuries:
        flags.append("injury_reported")
    return flags


def make_guardrail_node() -> Any:
    async def guardrail(state: FitCoachState) -> dict[str, Any]:
        flags = list(state.get("safety_flags", []))
        macros = state.get("macros") or {}
        new_numbers = state.get("plan_changed") or any(
            r.get("agent") == "nutrition" for r in state.get("contributions", [])
        )
        if new_numbers and macros.get("floor_applied"):
            flags.append("calorie_floor_applied")

        sources = [s for c in state.get("contributions", []) for s in c.get("sources", [])]
        answer = format_citations((state.get("draft_answer") or "").strip(), sources)
        notes = [NOTES[f] for f in dict.fromkeys(flags) if f in NOTES]
        if notes:
            answer = "\n\n".join([answer, *notes, DISCLAIMER]) if answer else "\n\n".join(notes)
        route = [*state.get("route", []), "guardrail"]
        return {
            "final_answer": answer,
            "safety_flags": list(dict.fromkeys(flags)),
            "route": route,
            "messages": [AIMessage(content=answer, name="fitcoach")],
        }

    return guardrail
