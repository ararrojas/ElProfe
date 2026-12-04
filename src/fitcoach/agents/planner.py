"""Plan nodes.

Survey path (mode = build_plan): `plan_nutrition` and `plan_training` run IN PARALLEL
(fan-out from the profile node), then `plan_finalize` joins them into a versioned
`FitnessPlan` stored in the session.

Chat path: the supervisor delegates edits ("swap the oats", "make it 3 days") to the
`plan_editor` agent, which decides what to regenerate. A change in the profile that moves
the numbers (new weight, new goal) always regenerates the nutrition side.
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from fitcoach.config import Settings
from fitcoach.domain import Contribution, FitnessPlan, NutritionPlan, TrainingPlan, UserProfile
from fitcoach.graph.state import FitCoachState
from fitcoach.planning.generators import macros_for, plan_nutrition, plan_training
from fitcoach.rag.retriever import HybridRetriever


async def _same[T](value: T) -> T:
    return value


def _profile(state: FitCoachState) -> UserProfile:
    return UserProfile.model_validate(state.get("profile") or {})


def outline(plan: FitnessPlan) -> str:
    """Short text version of a plan for prompts and contributions."""
    m = plan.nutrition.macros
    meals = "; ".join(
        f"{meal.name}: " + ", ".join(f"{i.food} ({i.amount})" for i in meal.items)
        for meal in plan.nutrition.meals
    )
    days = "; ".join(
        f"{d.title}: " + ", ".join(f"{e.name} {e.sets}x{e.reps}" for e in d.exercises)
        for d in plan.training.days
    )
    return (
        f"Plan v{plan.version}. Nutrition: {m.target_kcal} kcal, P{m.protein_g}/C{m.carbs_g}/"
        f"F{m.fat_g} g. Meals — {meals}. Training: {plan.training.split} — {days}."
    )


# ---------------------------------------------------------------------------- survey path
def make_plan_nutrition_node(
    llm: BaseChatModel, retriever: HybridRetriever, settings: Settings
) -> Any:
    async def plan_nutrition_node(state: FitCoachState) -> dict[str, Any]:
        plan = await plan_nutrition(llm, retriever, _profile(state), settings.plan_max_attempts)
        return {"draft_nutrition": plan.model_dump()}

    return plan_nutrition_node


def make_plan_training_node(
    llm: BaseChatModel, retriever: HybridRetriever, settings: Settings
) -> Any:
    async def plan_training_node(state: FitCoachState) -> dict[str, Any]:
        plan = await plan_training(llm, retriever, _profile(state), settings.plan_max_attempts)
        return {"draft_training": plan.model_dump()}

    return plan_training_node


def plan_ready_message(plan: FitnessPlan, profile: UserProfile) -> str:
    m = plan.nutrition.macros
    goal = (profile.goal or "").replace("_", " ")
    return (
        f"Your plan is ready! 🎉\n\n"
        f"- **Nutrition:** {m.target_kcal} kcal/day for {goal} — "
        f"{m.protein_g} g protein, {m.carbs_g} g carbs, {m.fat_g} g fat, "
        f"over {len(plan.nutrition.meals)} meals.\n"
        f"- **Training:** {plan.training.split}.\n\n"
        "Everything is in your plan. Tell me what to change — for example *swap a food*, "
        "*make it 3 days*, or *I can't do lunges* — and I'll update it."
    )


def make_plan_finalize_node() -> Any:
    async def plan_finalize(state: FitCoachState) -> dict[str, Any]:
        previous = state.get("plan")
        version = (previous or {}).get("version", 0) + 1
        plan = FitnessPlan(
            version=version,
            nutrition=NutritionPlan.model_validate(state["draft_nutrition"]),
            training=TrainingPlan.model_validate(state["draft_training"]),
            changelog=[
                *(previous or {}).get("changelog", []),
                f"v{version}: built from the intake survey",
            ],
        )
        return {
            "plan": plan.model_dump(),
            "plan_changed": True,
            "macros": plan.nutrition.macros.model_dump(),
            "draft_answer": plan_ready_message(plan, _profile(state)),
            "route": [*state.get("route", []), "plan_nutrition", "plan_training", "plan_finalize"],
            "draft_nutrition": None,
            "draft_training": None,
        }

    return plan_finalize


# ---------------------------------------------------------------------------- chat path
class PlanEditScope(BaseModel):
    nutrition: bool = Field(description="The meal plan must change.")
    training: bool = Field(description="The training plan must change.")
    summary: str = Field(description="One short sentence describing the change, for a changelog.")


EDITOR_PROMPT = """You maintain the user's fitness plan. Decide which part of the plan the \
requested change affects (nutrition = meals and foods; training = days, exercises, sets).
Mark both only if the request really touches both."""


def make_plan_editor_node(
    llm: BaseChatModel, retriever: HybridRetriever, settings: Settings
) -> Any:
    scoper = llm.with_structured_output(PlanEditScope)

    async def plan_editor(state: FitCoachState) -> dict[str, Any]:
        instruction = state.get("instruction", "")
        raw_plan = state.get("plan")
        if not raw_plan:  # the supervisor guard prevents this; defensive anyway
            content = "The user has no plan yet: they need to complete the intake survey."
            contribution = Contribution(
                agent="plan_editor", instruction=instruction, content=content
            )
            return {"contributions": [*state.get("contributions", []), contribution.model_dump()]}

        plan = FitnessPlan.model_validate(raw_plan)
        profile = _profile(state)
        raw = await scoper.ainvoke(
            [
                SystemMessage(EDITOR_PROMPT),
                HumanMessage(f"Current plan: {outline(plan)}\n\nRequested change: {instruction}"),
            ]
        )
        scope = raw if isinstance(raw, PlanEditScope) else PlanEditScope.model_validate(raw)

        # Deterministic triggers: new numbers or a new schedule always regenerate that side.
        numbers_moved = macros_for(profile) != plan.nutrition.macros or (
            profile.meals_per_day and profile.meals_per_day != len(plan.nutrition.meals)
        )
        schedule_moved = bool(
            profile.days_per_week and profile.days_per_week != len(plan.training.days)
        )
        redo_nutrition = scope.nutrition or bool(numbers_moved)
        redo_training = scope.training or schedule_moved
        if not (redo_nutrition or redo_training):
            redo_nutrition, redo_training = True, True  # unclear request: let both try

        attempts = settings.plan_max_attempts
        nutrition, training = await asyncio.gather(  # both sides in parallel when needed
            plan_nutrition(llm, retriever, profile, attempts, instruction, plan.nutrition)
            if redo_nutrition
            else _same(plan.nutrition),
            plan_training(llm, retriever, profile, attempts, instruction, plan.training)
            if redo_training
            else _same(plan.training),
        )

        version = plan.version + 1
        new_plan = FitnessPlan(
            version=version,
            nutrition=nutrition,
            training=training,
            changelog=[*plan.changelog, f"v{version}: {scope.summary}"],
        )
        changed = [n for n, f in (("nutrition", redo_nutrition), ("training", redo_training)) if f]
        contribution = Contribution(
            agent="plan_editor",
            instruction=instruction,
            content=(
                f"Plan updated to v{version} ({' and '.join(changed)} regenerated): "
                f"{scope.summary}\nNew plan: {outline(new_plan)}"
            ),
            tools_used=[f"plan_{name}" for name in changed],
        )
        return {
            "plan": new_plan.model_dump(),
            "plan_changed": True,
            "macros": new_plan.nutrition.macros.model_dump(),
            "contributions": [*state.get("contributions", []), contribution.model_dump()],
        }

    return plan_editor
