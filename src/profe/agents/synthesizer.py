"""Final-answer writers: the LLM synthesizer and the deterministic "ask for data" node."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from profe.domain import UserProfile
from profe.graph.state import ProfeState
from profe.llm import message_text

SYNTH_PROMPT = """You are Profe, a friendly gym & nutrition assistant. Write the reply to \
the user's latest message.
- Users may call you "profe" ("hey profe", "profe, can you..."): that is your name, so
  answer as yourself, warmly; it is never a food, an exercise or personal data.
- Reply in the language of the user's latest message (English message → English reply,
  no Spanish greeting).
- Use ONLY the specialists' contributions for facts and numbers; copy numbers exactly.
- Keep the [file#section] citations the coach provided, at most once per paragraph or list
  item (they are turned into numbered references later). Never cite anything else (no agent
  names such as [plan_editor] or [nutrition]).
- If there are no contributions, answer conversationally; for off-topic requests, say you
  only help with training and nutrition.
- If profile values were rejected as invalid, tell the user which ones and ask again.
- If safety flags are present, do not give a plan that ignores them; be supportive.
- If the plan_editor contributed, describe ONLY the "changes actually applied" it lists,
  in 1-3 bullets (the user sees the full plan next to the chat). If something was blocked
  by the safety checks, say what and why (e.g. their lactose allergy) and what was used
  instead. If it says NO change was applied, say so honestly and suggest an alternative.
  Never claim a change that is not in its list.
- If its notes name a "Profe recipe", say which recipe each meal now uses (the steps
  are in the plan) and name each adapted ingredient exactly as listed (e.g. "made with a
  lactose-free whey isolate"). If they say "No cookbook recipe was used", say so and why;
  never present loose ingredients as a recipe.
- ONLY if the notes contain the heading "Safety warnings for the reply", start with one
  sentence naming the food the user asked for and the safe version used ("<food> contains
  <allergen>, so I used <safe version>"). Never mention a food the user did not ask for.
- Markdown, concise: short paragraphs or bullet lists. No medical diagnoses."""

FIELD_QUESTIONS: dict[str, str] = {
    "weight_kg": "your weight (kg)",
    "height_cm": "your height (cm)",
    "age": "your age",
    "sex": "your sex (male/female, used by the BMR formula)",
    "activity": "your activity level (sedentary, light, moderate, active or very active)",
    "goal": "your goal (lose fat, gain muscle, recomp, maintain or strength)",
}


def make_synthesizer_node(llm: BaseChatModel) -> Any:
    async def synthesizer(state: ProfeState) -> dict[str, Any]:
        recent = state.get("messages", [])[-7:]
        history = "\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'Coach'}: {message_text(m)[:500]}"
            for m in recent
        )
        context = {
            "summary": state.get("summary") or None,
            "profile": UserProfile.model_validate(state.get("profile") or {}).describe(),
            "macros": state.get("macros"),
            "invalid_profile_values": state.get("invalid_fields") or None,
            "safety_flags": state.get("safety_flags") or None,
            "supervisor_instruction": state.get("instruction") or None,
            "contributions": [
                {"agent": c["agent"], "content": c["content"]}
                for c in state.get("contributions", [])
            ],
        }
        reply = await llm.ainvoke(
            [
                SystemMessage(SYNTH_PROMPT),
                HumanMessage(
                    f"Recent conversation (last line is the message to answer):\n{history}\n\n"
                    f"Context:\n{json.dumps(context, indent=1, default=str)}"
                ),
            ]
        )
        return {"draft_answer": message_text(reply)}

    return synthesizer


def make_ask_profile_node() -> Any:
    async def ask_profile(state: ProfeState) -> dict[str, Any]:
        profile = UserProfile.model_validate(state.get("profile") or {})
        missing = [FIELD_QUESTIONS[f] for f in profile.missing_for_macros()]
        lines = []
        if invalid := state.get("invalid_fields"):
            lines.append(
                "Some values don't look right, so I didn't save them: " + "; ".join(invalid) + "."
            )
        lines.append("To calculate your calories and macros I still need:")
        lines.extend(f"- {item}" for item in missing)
        return {"draft_answer": "\n".join(lines)}

    return ask_profile
