"""Plan generators: deterministic numbers + RAG context + LLM drafting + checks + repair.

Each generator follows the same loop:
  1. numbers come from the calculators (macros, per-meal targets), never from the LLM,
  2. relevant passages are retrieved from the knowledge base (hybrid search),
  3. the LLM drafts the plan with structured output,
  4. deterministic checks (allergies, diet, equipment, counts) produce feedback,
  5. one more attempt with that feedback; whatever is still wrong is removed.

The same functions build a plan from the survey and edit an existing plan from the chat
(`change` + `current`), so both paths obey the same rules.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from fitcoach.domain import (
    FoodItem,
    MacroResult,
    NutritionPlan,
    PlannedMeal,
    Source,
    TrainingDay,
    TrainingPlan,
    UserProfile,
)
from fitcoach.planning.checks import (
    food_rules,
    meal_issues,
    scrub_items,
    scrub_training,
    training_issues,
)
from fitcoach.rag.retriever import HybridRetriever, RetrievedChunk, SearchFilters
from fitcoach.tools.nutrition import MacroInput, MealSplitInput, compute_macros, compute_meal_split

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------- LLM drafts
class MealDraft(BaseModel):
    name: str = Field(
        description="Descriptive name, e.g. 'Breakfast', 'Lunch', 'Post-workout snack'."
    )
    items: list[FoodItem] = Field(description="2-6 foods with portions.")


class MealPlanDraft(BaseModel):
    meals: list[MealDraft]
    tips: list[str] = Field(description="2-4 short practical tips, no numbers of calories.")


class TrainingDraft(BaseModel):
    split: str
    days: list[TrainingDay]
    warmup: str = Field(description="One or two sentences.")
    progression: str = Field(description="How to progress week to week, 1-3 sentences.")


MEAL_PROMPT = """You are a sports dietitian writing a one-day meal plan the user can repeat \
and vary.
- The calorie and protein targets per meal are FIXED: size the portions to hit them
  roughly. Do not write calorie or macro numbers yourself.
- NEVER use a forbidden food (allergies, diet, dislikes), not even as an ingredient.
- Prefer the user's favourite foods when they fit the targets; otherwise use simple,
  affordable foods. Portions in grams or household measures.
- Name meals by time of day (Breakfast, Lunch, Snack, Dinner...), not "Meal 1".
- Use the knowledge passages for food choices; keep tips short and practical."""

TRAINING_PROMPT = """You are a strength coach writing a weekly training plan.
- Exactly one entry per training day; 4-7 exercises per day (compound lifts first).
- Only use exercises possible with the user's equipment: gym = anything; home_dumbbells
  = dumbbells, bodyweight, resistance bands, a bench; bodyweight = no equipment except
  an optional pull-up bar.
- Base the split, sets, reps and rest on the knowledge passages and the user's level and
  goal. Avoid exercises that load any injury the user reports.
- reps is a string ("8-10", "12-15", "30 s"); rest_s is in seconds."""


def _passages(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{c.file}#{c.section}]\n{c.text}" for c in chunks) or "none"


def _sources(chunks: list[RetrievedChunk]) -> list[Source]:
    seen: dict[tuple[str, str], Source] = {}
    for c in chunks:
        seen.setdefault((c.file, c.section), Source(file=c.file, section=c.section, score=c.score))
    return list(seen.values())


async def _search_all(
    retriever: HybridRetriever, queries: list[tuple[str, SearchFilters | None]]
) -> list[RetrievedChunk]:
    results = await asyncio.gather(
        *(retriever.search(q, f, top_k=2) for q, f in queries), return_exceptions=True
    )
    chunks: dict[tuple[str, str], RetrievedChunk] = {}
    for result in results:
        if isinstance(result, BaseException):
            log.warning("plan retrieval failed: %s", result)
            continue
        for chunk in result:
            chunks.setdefault((chunk.file, chunk.section), chunk)
    return list(chunks.values())


async def _draft[T: BaseModel](
    llm: BaseChatModel,
    schema: type[T],
    messages: list[BaseMessage],
    check: Any,
    attempts: int,
) -> tuple[T, list[str]]:
    """Ask for a draft; on failed checks, send the problems back and try again."""
    structured = llm.with_structured_output(schema)
    draft: T | None = None
    issues: list[str] = []
    for _ in range(max(attempts, 1)):
        raw = await structured.ainvoke(messages)
        draft = raw if isinstance(raw, schema) else schema.model_validate(raw)
        issues = check(draft)
        if not issues:
            break
        log.info("%s draft rejected: %s", schema.__name__, issues)
        messages = [
            *messages,
            HumanMessage(
                "Your previous draft was:\n"
                + draft.model_dump_json()
                + "\n\nIt breaks these rules:\n- "
                + "\n- ".join(issues)
                + "\nReturn the complete corrected plan."
            ),
        ]
    assert draft is not None
    return draft, issues


# ---------------------------------------------------------------------------- nutrition
def macros_for(profile: UserProfile) -> MacroResult:
    return compute_macros(MacroInput.model_validate(profile.model_dump()))


async def plan_nutrition(
    llm: BaseChatModel,
    retriever: HybridRetriever,
    profile: UserProfile,
    attempts: int = 2,
    change: str | None = None,
    current: NutritionPlan | None = None,
) -> NutritionPlan:
    macros = macros_for(profile)
    n_meals = profile.meals_per_day or 4
    split = compute_meal_split(
        MealSplitInput(
            target_kcal=macros.target_kcal, protein_g=macros.protein_g, meals_per_day=n_meals
        )
    ).meals
    rules = food_rules(profile)
    diet = profile.diet or "omnivore"
    chunks = await _search_all(
        retriever,
        [
            (f"best protein sources for a {diet} diet", SearchFilters(category="nutrition")),
            (f"nutrition and meal timing for {profile.goal}", SearchFilters(category="nutrition")),
        ],
    )
    brief = {
        "profile": profile.describe(),
        "daily_targets": macros.model_dump(
            include={"target_kcal", "protein_g", "carbs_g", "fat_g"}
        ),
        "meals": [f"meal {m.meal}: ~{m.kcal} kcal, ~{m.protein_g} g protein" for m in split],
        "forbidden_foods": [f"{', '.join(r.terms[:12])} ({r.reason})" for r in rules] or "none",
        "favourite_foods": profile.favorite_foods or "not given",
    }
    request = f"Write the meal plan.\n{json.dumps(brief, indent=1)}"
    if change and current:
        request += (
            "\n\nThis is an EDIT of the user's current meal plan:\n"
            + json.dumps([m.model_dump(include={"name", "items"}) for m in current.meals])
            + f"\nRequested change: {change}\nChange only what is needed; keep the rest."
        )
    messages: list[BaseMessage] = [
        SystemMessage(MEAL_PROMPT),
        HumanMessage(f"{request}\n\nKnowledge passages:\n{_passages(chunks)}"),
    ]
    draft, issues = await _draft(
        llm,
        MealPlanDraft,
        messages,
        lambda d: meal_issues([m.items for m in d.meals], n_meals, rules),
        attempts,
    )

    tips = list(draft.tips[:4])
    meals: list[PlannedMeal] = []
    for target, meal in zip(split, draft.meals, strict=False):
        items, removed = scrub_items(meal.items, rules)
        if removed:
            tips.append("Removed for your safety: " + ", ".join(removed) + ".")
        meals.append(
            PlannedMeal(name=meal.name, items=items, kcal=target.kcal, protein_g=target.protein_g)
        )
    if len(meals) < n_meals:  # the model returned too few meals: keep the totals honest
        tips.append(f"Only {len(meals)} meals were planned; spread the remaining target evenly.")
    if issues:
        log.warning("meal plan repaired after checks: %s", issues)
    return NutritionPlan(macros=macros, meals=meals, tips=tips, sources=_sources(chunks))


# ---------------------------------------------------------------------------- training
async def plan_training(
    llm: BaseChatModel,
    retriever: HybridRetriever,
    profile: UserProfile,
    attempts: int = 2,
    change: str | None = None,
    current: TrainingPlan | None = None,
) -> TrainingPlan:
    level = profile.experience or "beginner"
    days = profile.days_per_week or 3
    queries: list[tuple[str, SearchFilters | None]] = [
        (
            f"{days} day per week routine for {level}",
            SearchFilters(category="routines", level=level),
        ),
        (f"sets reps and rest for {profile.goal}", SearchFilters(category="training")),
        ("weekly volume sets per muscle group", SearchFilters(category="training")),
    ]
    if profile.equipment in ("home_dumbbells", "bodyweight"):
        queries.append((f"home workout with {profile.equipment}", None))
    if profile.injuries:
        queries.append((f"training around {profile.injuries}", SearchFilters(category="safety")))
    chunks = await _search_all(retriever, queries)

    brief = {
        "profile": profile.describe(),
        "training_days": days,
        "equipment": profile.equipment or "gym",
        "injuries_or_limitations": profile.injuries or "none",
    }
    request = f"Write the weekly training plan.\n{json.dumps(brief, indent=1)}"
    if change and current:
        request += (
            "\n\nThis is an EDIT of the user's current plan:\n"
            + current.model_dump_json(exclude={"sources"})
            + f"\nRequested change: {change}\nChange only what is needed; keep the rest."
        )
    messages: list[BaseMessage] = [
        SystemMessage(TRAINING_PROMPT),
        HumanMessage(f"{request}\n\nKnowledge passages:\n{_passages(chunks)}"),
    ]
    draft, issues = await _draft(
        llm, TrainingDraft, messages, lambda d: training_issues(d.days, profile), attempts
    )
    clean_days, removed = scrub_training(draft.days, profile)
    progression = draft.progression
    if removed:
        progression += " (Removed exercises that need equipment you don't have: "
        progression += ", ".join(removed) + ".)"
    if issues:
        log.warning("training plan repaired after checks: %s", issues)
    return TrainingPlan(
        split=draft.split,
        days=clean_days,
        warmup=draft.warmup,
        progression=progression,
        sources=_sources(chunks),
    )
