"""Profile extractor: first node of every turn.

1. Resets the per-turn fields.
2. Runs the deterministic input safety checks.
3. Extracts any body stats / goal the user just stated (LLM structured output) and merges
   them into the persisted `UserProfile`, field by field. An impossible value (e.g. a
   weight of -5 kg) is rejected by Pydantic and reported back instead of being stored.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from profe.agents.guardrail import detect_input_flags, intake_flags
from profe.config import Settings
from profe.domain import IntakeForm, ProfileUpdate, UserProfile
from profe.graph.state import TURN_RESET, ProfeState
from profe.llm import message_text

PROFILE_PROMPT = """The assistant is called Profe; "profe" in a message is the user \
addressing it, never a food, a name or personal data. \
Extract ONLY the personal data the user states in their latest message: \
weight, height, age, sex, activity level, goal, training experience, days per week, body fat, \
equipment, diet, meals per day, new allergies, foods they dislike or want removed, foods \
they like or want added. Convert imperial units to metric. Leave a field null (or a list \
empty) if it is not stated in THIS message. Copy numbers exactly as stated, even if they \
look wrong (validation happens later)."""

LIST_UPDATES = {
    "add_allergies": "allergies",
    "add_disliked_foods": "disliked_foods",
    "add_favorite_foods": "favorite_foods",
}


def merge_profile(current: UserProfile, update: ProfileUpdate) -> tuple[UserProfile, list[str]]:
    """Apply valid fields of `update`; return the new profile and the rejected fields."""
    data = current.model_dump()
    invalid: list[str] = []
    for field, value in update.model_dump().items():
        if value is None or value == []:
            continue
        if field in LIST_UPDATES:  # list fields are additive; a liked food is no longer disliked
            target = LIST_UPDATES[field]
            value = list(dict.fromkeys([*data[target], *(v.strip().lower() for v in value)]))
            if target == "favorite_foods":
                data["disliked_foods"] = [f for f in data["disliked_foods"] if f not in value]
            if target == "disliked_foods":
                data["favorite_foods"] = [f for f in data["favorite_foods"] if f not in value]
            field = target
        try:
            data = UserProfile.model_validate({**data, field: value}).model_dump()
        except ValidationError as exc:
            reason = exc.errors(include_url=False)[0]["msg"]
            invalid.append(f"{field}={value!r} ({reason})")
    return UserProfile.model_validate(data), invalid


def last_user_text(state: ProfeState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return message_text(message)
    return ""


def make_profile_node(llm: BaseChatModel, settings: Settings) -> Any:
    extractor = llm.with_structured_output(ProfileUpdate)

    async def profile_node(state: ProfeState) -> dict[str, Any]:
        if state.get("mode") == "build_plan":  # survey: already validated, no LLM needed
            intake = IntakeForm.model_validate(state.get("intake") or {})
            return {
                **TURN_RESET,
                "profile": intake.to_profile().model_dump(),
                "safety_flags": intake_flags(intake),
            }
        text = last_user_text(state)
        current = UserProfile.model_validate(state.get("profile") or {})
        raw = await extractor.ainvoke(
            [
                SystemMessage(PROFILE_PROMPT),
                HumanMessage(f"Known profile: {current.describe()}\n\nLatest message: {text}"),
            ]
        )
        update = raw if isinstance(raw, ProfileUpdate) else ProfileUpdate.model_validate(raw)
        profile, invalid = merge_profile(current, update)
        return {
            **TURN_RESET,
            "profile": profile.model_dump(),
            "invalid_fields": invalid,
            "safety_flags": detect_input_flags(text, settings),
        }

    return profile_node
