"""The two specialist agents: Coach (RAG + training tools) and Nutrition (calculators)."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from fitcoach.agents.specialist import run_specialist
from fitcoach.config import Settings
from fitcoach.domain import Contribution, MacroResult, Source, UserProfile
from fitcoach.graph.state import FitCoachState

COACH_PROMPT = """You are an evidence-based strength & conditioning coach.
- ALWAYS call `search_knowledge` before answering; base every claim on the returned passages
  and cite them inline as [file#section], once per paragraph or list item (at its end),
  never after every sentence. Use the category/level/exercise filters when they fit.
- If the passages do not cover the question, say so plainly. Never invent sources.
- If the user gives a weight × reps, use `estimate_one_rep_max` for any load numbers.
- Adapt to the user profile (level, goal, days per week). Be concise and practical.
- For a recipe question, search with category "recipes" and only offer recipes found
  there (FitCoach's own cookbook), with their macros as written; never invent a recipe.
User profile: {profile}"""

NUTRITION_PROMPT = """You are a sports nutritionist.
- NEVER compute numbers yourself: call `calculate_macros` with the user's data, and
  `split_into_meals` if meals are requested. Report the numbers exactly as returned.
- If a tool returns an error, read its details: fix the arguments if you can, otherwise
  explain which value is invalid.
- Add brief, practical food guidance (protein sources, timing) without new numbers.
User profile: {profile}"""


def _profile(state: FitCoachState) -> UserProfile:
    return UserProfile.model_validate(state.get("profile") or {})


def make_coach_node(llm: BaseChatModel, tools: list[BaseTool], settings: Settings) -> Any:
    async def coach(state: FitCoachState) -> dict[str, Any]:
        run = await run_specialist(
            llm,
            tools,
            COACH_PROMPT.format(profile=_profile(state).describe()),
            state.get("instruction", ""),
            settings.specialist_max_iterations,
        )
        sources: dict[tuple[str, str], Source] = {}
        for result in run.results_of("search_knowledge"):
            for hit in result.get("results", []):
                key = (hit["file"], hit["section"])
                if key not in sources:
                    sources[key] = Source(
                        file=hit["file"], section=hit["section"], score=hit["score"]
                    )
        contribution = Contribution(
            agent="coach",
            instruction=state.get("instruction", ""),
            content=run.text,
            tools_used=[r.name for r in run.tool_records],
            sources=list(sources.values()),
        )
        return {"contributions": [*state.get("contributions", []), contribution.model_dump()]}

    return coach


def make_nutrition_node(llm: BaseChatModel, tools: list[BaseTool], settings: Settings) -> Any:
    async def nutrition(state: FitCoachState) -> dict[str, Any]:
        run = await run_specialist(
            llm,
            tools,
            NUTRITION_PROMPT.format(profile=_profile(state).describe()),
            state.get("instruction", ""),
            settings.specialist_max_iterations,
        )
        contribution = Contribution(
            agent="nutrition",
            instruction=state.get("instruction", ""),
            content=run.text,
            tools_used=[r.name for r in run.tool_records],
        )
        update: dict[str, Any] = {
            "contributions": [*state.get("contributions", []), contribution.model_dump()]
        }
        results = run.results_of("calculate_macros")
        if results:  # the last successful calculation becomes the session's macros
            update["macros"] = MacroResult.model_validate(results[-1]).model_dump()
        return update

    return nutrition
