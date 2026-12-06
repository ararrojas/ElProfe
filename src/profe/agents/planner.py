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
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from profe.agents.profile import last_user_text
from profe.config import Settings
from profe.domain import Contribution, FitnessPlan, NutritionPlan, TrainingPlan, UserProfile
from profe.graph.state import ProfeState
from profe.planning.checks import food_rules
from profe.planning.generators import macros_for, plan_nutrition, plan_training
from profe.rag.retriever import HybridRetriever


async def _same[T](value: T) -> T:
    return value


def _profile(state: ProfeState) -> UserProfile:
    return UserProfile.model_validate(state.get("profile") or {})


def outline(plan: FitnessPlan) -> str:
    """Short text version of a plan for prompts and contributions."""
    m = plan.nutrition.macros
    meals = "; ".join(
        f"{meal.name}"
        + (f" [recipe: {meal.recipe.title}]" if meal.recipe else "")
        + ": "
        + ", ".join(f"{i.food} ({i.amount})" for i in meal.items)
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
    async def plan_nutrition_node(state: ProfeState) -> dict[str, Any]:
        plan = await plan_nutrition(llm, retriever, _profile(state), settings.plan_max_attempts)
        return {"draft_nutrition": plan.model_dump()}

    return plan_nutrition_node


def make_plan_training_node(
    llm: BaseChatModel, retriever: HybridRetriever, settings: Settings
) -> Any:
    async def plan_training_node(state: ProfeState) -> dict[str, Any]:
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
    async def plan_finalize(state: ProfeState) -> dict[str, Any]:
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
DAYS = r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekend)s?\b"


# A treat meal is a bigger meal: typical calories, used when the user names the treat but
# no number ("pizza on friday night"). The other meals shrink to keep the day's total.
TREATS = {
    "pizza": 800, "burger": 750, "hamburger": 750, "burrito": 750, "lasagna": 750,
    "pasta": 700, "sushi": 700, "tacos": 700, "kebab": 750, "fries": 600, "ramen": 700,
    "cheat meal": 900, "ice cream": 400, "cake": 400, "dessert": 400,
}  # fmt: skip
MEAL_WORDS = {
    "breakfast": "breakfast", "morning": "breakfast", "lunch": "lunch", "noon": "lunch",
    "snack": "snack", "afternoon": "snack", "dinner": "dinner", "night": "dinner",
    "tonight": "dinner", "evening": "dinner", "supper": "dinner",
}  # fmt: skip


def named_meals(text: str, plan: FitnessPlan) -> list[str]:
    """Plan meals the user's own words name ("I don't like the breakfast" → Breakfast).

    A fallback for when the scoper lists no meal, so a one-meal request cannot rewrite the
    whole day. Nothing for "everything except breakfast" or "all my meals"."""
    lowered = text.lower()
    if re.search(r"\b(?:except|but not|all|every|whole|entire)\b", lowered):
        return []
    words = {word for key, word in MEAL_WORDS.items() if re.search(rf"\b{key}s?\b", lowered)}
    return [m.name for m in plan.nutrition.meals if any(w in m.name.lower() for w in words)]


def treat_meal_kcal(text: str, plan: FitnessPlan, scoped: list[str]) -> dict[str, int]:
    """{meal: kcal} when the user asks for a treat that the current meal is too small for."""
    lowered = text.lower()
    treat = next((t for t in TREATS if re.search(rf"\b{t}s?\b", lowered)), None)
    if treat is None:
        return {}
    names = [m.name for m in plan.nutrition.meals]
    wanted = (
        scoped[:1]
        or [word for key, word in MEAL_WORDS.items() if re.search(rf"\b{key}\b", lowered)][:1]
    )
    for meal in plan.nutrition.meals:
        if wanted and wanted[0].lower() in meal.name.lower() and meal.kcal < TREATS[treat] - 50:
            return {meal.name: TREATS[treat]}
    if not wanted and names:  # "I want pizza" with no meal named: the last meal of the day
        last = plan.nutrition.meals[-1]
        if last.kcal < TREATS[treat] - 50:
            return {last.name: TREATS[treat]}
    return {}


class MealKcal(BaseModel):
    meal: str = Field(description="Meal name, copied exactly from the plan.")
    kcal: int = Field(ge=100, le=3000)


class PlanEditScope(BaseModel):
    nutrition: bool = Field(description="The meal plan must change.")
    training: bool = Field(description="The training plan must change.")
    meals: list[str] = Field(
        default_factory=list,
        description=(
            "Names of the meals to change, copied exactly from the plan (e.g. ['Afternoon "
            "Snack']). Empty if the change affects every meal or no meal."
        ),
    )
    meal_kcal: list[MealKcal] = Field(
        default_factory=list,
        description=(
            "Only when the user wants a meal bigger or smaller than the others (pizza night, "
            "a big lunch, a light breakfast): that meal's calories, using the number they "
            "gave or a sensible one (a pizza dinner ~800 kcal). The other meals are resized "
            "automatically so the daily total stays the same. Empty otherwise."
        ),
    )
    summary: str = Field(description="One short sentence describing the requested change.")


EDITOR_PROMPT = """You maintain the user's fitness plan ("profe" in a message is the user \
addressing the assistant, not a food or exercise). Decide which part of the plan the \
requested change affects (nutrition = meals and foods; training = days, exercises, sets).
Mark both only if the request really touches both. List the meals the request is about, \
using their exact names; follow-ups like "I prefer yogurt" refer to the meal discussed in \
the recent conversation. A treat meal ("pizza on friday night", "burger for lunch", a \
cheat meal) is a bigger meal: set meal_kcal for it even if the user gives no number."""


def _foods(meal: Any) -> list[str]:
    return [i.food for i in meal.items]


def _names(day: Any) -> list[str]:
    return [e.name for e in day.exercises]


def _delta(label: str, old: list[str], new: list[str]) -> str | None:
    old_l, new_l = {o.lower() for o in old}, {n.lower() for n in new}
    added = [n for n in new if n.lower() not in old_l]
    removed = [o for o in old if o.lower() not in new_l]
    if not added and not removed:
        return None
    parts = []
    if added:
        parts.append("added " + ", ".join(added))
    if removed:
        parts.append("removed " + ", ".join(removed))
    return f"{label}: " + "; ".join(parts)


def plan_changes(old: FitnessPlan, new: FitnessPlan) -> list[str]:
    """What really changed between two plans (computed, never taken from the LLM)."""
    changes: list[str] = []
    om, nm = old.nutrition.macros, new.nutrition.macros
    if om.target_kcal != nm.target_kcal or om.protein_g != nm.protein_g:
        changes.append(
            f"Daily target: {om.target_kcal} → {nm.target_kcal} kcal, "
            f"protein {om.protein_g} → {nm.protein_g} g"
        )
    if len(old.nutrition.meals) != len(new.nutrition.meals):
        changes.append(f"Meals per day: {len(old.nutrition.meals)} → {len(new.nutrition.meals)}")
    for o, n in zip(old.nutrition.meals, new.nutrition.meals, strict=False):
        old_r, new_r = o.recipe.title if o.recipe else None, n.recipe.title if n.recipe else None
        if old_r != new_r:
            changes.append(
                f"{n.name}: now the {new_r} recipe"
                if new_r
                else f"{n.name}: replaced the {old_r} recipe with " + ", ".join(_foods(n))
            )
        elif delta := _delta(n.name, _foods(o), _foods(n)):
            changes.append(delta)
        if abs(o.kcal - n.kcal) >= 50:  # a resized meal (e.g. pizza night)
            changes.append(f"{n.name}: {o.kcal} → {n.kcal} kcal")
    if len(old.training.days) != len(new.training.days):
        changes.append(f"Training days: {len(old.training.days)} → {len(new.training.days)}")
    if old.training.split != new.training.split:
        changes.append(f"Split: {old.training.split} → {new.training.split}")
    for od, nd in zip(old.training.days, new.training.days, strict=False):
        if delta := _delta(nd.title, _names(od), _names(nd)):
            changes.append(delta)
    return changes


def make_plan_editor_node(
    llm: BaseChatModel, retriever: HybridRetriever, settings: Settings
) -> Any:
    scoper = llm.with_structured_output(PlanEditScope)

    async def plan_editor(state: ProfeState) -> dict[str, Any]:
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
        recent = "\n".join(
            f"{type(m).__name__.removesuffix('Message')}: {str(m.content)[:300]}"
            for m in state.get("messages", [])[-5:]
        )
        raw = await scoper.ainvoke(
            [
                SystemMessage(EDITOR_PROMPT),
                HumanMessage(
                    f"Current plan: {outline(plan)}\n\nRecent conversation:\n{recent}\n\n"
                    f"Requested change: {instruction}"
                ),
            ]
        )
        scope = raw if isinstance(raw, PlanEditScope) else PlanEditScope.model_validate(raw)
        user_text = last_user_text(state)
        if scope.nutrition and not scope.meals:
            scope.meals = named_meals(user_text, plan)

        # Deterministic triggers: new numbers or a new schedule always regenerate that side.
        numbers_moved = macros_for(profile) != plan.nutrition.macros or (
            profile.meals_per_day and profile.meals_per_day != len(plan.nutrition.meals)
        )
        schedule_moved = bool(
            profile.days_per_week and profile.days_per_week != len(plan.training.days)
        )
        current_kcal = {m.name.lower(): m.kcal for m in plan.nutrition.meals}
        # Without a number from the user, a treat only ever makes a meal bigger: a default
        # like "pizza ≈ 800 kcal" must not shrink an 884 kcal dinner on a high-calorie plan.
        gave_number = bool(re.search(r"\b\d{3,4}\s*(?:k?cals?)?\b", user_text))
        fixed = (
            {
                m.meal: m.kcal
                for m in scope.meal_kcal
                if gave_number or m.kcal > current_kcal.get(m.meal.lower(), 0)
            }
            or treat_meal_kcal(user_text, plan, scope.meals)
            or None
        )
        redo_nutrition = scope.nutrition or bool(numbers_moved) or bool(fixed)
        redo_training = scope.training or schedule_moved
        if not (redo_nutrition or redo_training):
            redo_nutrition, redo_training = True, True  # unclear request: let both try

        attempts = settings.plan_max_attempts
        report: list[str] = []
        # Targeted edit only when the numbers did not move (otherwise every meal is resized).
        targets = scope.meals if not (numbers_moved or fixed) else None
        nutrition, training = await asyncio.gather(  # both sides in parallel when needed
            plan_nutrition(
                llm,
                retriever,
                profile,
                attempts,
                instruction,
                plan.nutrition,
                targets,
                report,
                meal_kcal=fixed,
                user_text=user_text,
            )
            if redo_nutrition
            else _same(plan.nutrition),
            plan_training(llm, retriever, profile, attempts, instruction, plan.training, report)
            if redo_training
            else _same(plan.training),
        )
        candidate = plan.model_copy(update={"nutrition": nutrition, "training": training})
        changes = plan_changes(plan, candidate)
        changed = [n for n, f in (("nutrition", redo_nutrition), ("training", redo_training)) if f]
        blocked = "\n".join(f"- {r}" for r in report) or "- nothing"
        if changes and re.search(DAYS, instruction + " " + last_user_text(state), re.IGNORECASE):
            blocked += (
                "\n- The plan is one daily template (no per-weekday plans): say the change "
                "applies to the daily plan and they can ask to switch back after that day"
            )
        # Deterministic warning: the user's own message names a food that breaks a rule
        # (e.g. "yogurt" with a lactose allergy) → the reply must say a safe version was used.
        conflicts = [
            f"- the user asked for '{term}', which conflicts with their {rule.reason}: "
            "warn them, and point out the safe version used (e.g. lactose-free) if any"
            for rule in food_rules(profile)
            if (term := rule.violates(last_user_text(state)))  # the user's words only
        ]
        if conflicts:
            blocked += "\nSafety warnings for the reply:\n" + "\n".join(conflicts)

        if not changes:  # be honest: no new version for a plan that did not change
            content = (
                f"Requested: {scope.summary}\nNO change was applied to the plan: it already "
                "matches the request, or the request was blocked (see the notes). Say which, "
                "plainly.\n"
                f"Notes from the safety checks and the cookbook:\n{blocked}"
            )
            update: dict[str, Any] = {}
        else:
            version = plan.version + 1
            new_plan = candidate.model_copy(
                update={
                    "version": version,
                    "changelog": [*plan.changelog, f"v{version}: " + "; ".join(changes)[:240]],
                }
            )
            content = (
                f"Requested: {scope.summary}\nPlan updated to v{version}. Changes actually "
                "applied:\n"
                + "\n".join(f"- {c}" for c in changes)
                + f"\nNotes from the safety checks and the cookbook:\n{blocked}"
            )
            update = {
                "plan": new_plan.model_dump(),
                "plan_changed": True,
                "macros": new_plan.nutrition.macros.model_dump(),
            }
        contribution = Contribution(
            agent="plan_editor",
            instruction=instruction,
            content=content,
            tools_used=[f"plan_{name}" for name in changed],
        )
        return {
            **update,
            "contributions": [*state.get("contributions", []), contribution.model_dump()],
        }

    return plan_editor
