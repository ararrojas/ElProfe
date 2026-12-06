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
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from profe.domain import (
    FoodItem,
    MacroResult,
    NutritionPlan,
    PlannedMeal,
    RecipeUse,
    Source,
    TrainingDay,
    TrainingPlan,
    UserProfile,
)
from profe.planning.checks import (
    food_rules,
    meal_issues,
    scrub_items,
    scrub_training,
    training_issues,
)
from profe.rag.retriever import HybridRetriever, RetrievedChunk, SearchFilters
from profe.recipes import Recipe, RecipeBook, get_recipe_book
from profe.tools.nutrition import MacroInput, Meal, compute_macros

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------- LLM drafts
class MealDraft(BaseModel):
    name: str = Field(
        description="Descriptive name, e.g. 'Breakfast', 'Lunch', 'Post-workout snack'."
    )
    items: list[FoodItem] = Field(description="2-6 foods with portions.")
    recipe: str | None = Field(
        default=None,
        description="Id of a cookbook recipe used for this meal, or null for a simple meal.",
    )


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
- Every meal is a real dish people eat (porridge, a shake, an omelette, a rice bowl),
  not a list of macro sources. Dry foods need their liquid and form: oats are cooked in
  milk or water (or overnight oats), protein powder is mixed into a shake, the porridge
  or yogurt. Cooking oil only goes in savoury cooked meals (pan, salad dressing); never
  add oil to oats, shakes, yogurt or fruit to reach a fat target: use nuts, nut butter,
  seeds or eggs there instead.
- When the user says they don't like a meal, write a clearly different one (different
  main foods), not the same foods renamed ("oats" for "oatmeal").
- Use the knowledge passages for food choices; keep tips short and practical.
- Cookbook: you may use a listed recipe for a meal whose kcal target it fits (set
  `recipe` to its id and list its main ingredients in items; the portions are scaled
  for you). Use recipes for at most half of the meals, matching the meal type (breakfast
  recipes at breakfast, desserts as a snack), and never a recipe that is not listed.
  When the user asks for a recipe, use a listed one that fits the meal they named."""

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
    retriever: HybridRetriever,
    queries: list[tuple[str, SearchFilters | None]],
    top_k: int = 2,
) -> list[RetrievedChunk]:
    results = await asyncio.gather(
        *(retriever.search(q, f, top_k=top_k) for q, f in queries), return_exceptions=True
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
) -> tuple[T, list[str], list[str]]:
    """Ask for a draft; on failed checks, send the problems back and try again.

    Returns the last draft, its remaining issues and every issue seen on the way (so the
    user can be told what was blocked, e.g. a food they asked for and are allergic to)."""
    structured = llm.with_structured_output(schema)
    draft: T | None = None
    issues: list[str] = []
    seen: list[str] = []
    for _ in range(max(attempts, 1)):
        raw = await structured.ainvoke(messages)
        draft = raw if isinstance(raw, schema) else schema.model_validate(raw)
        issues = check(draft)
        seen.extend(i for i in issues if i not in seen)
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
                + "\nReturn the complete corrected plan. If the user asked for a forbidden "
                "food, use a safe version that keeps the spirit of the request (e.g. a "
                "lactose-free, gluten-free or plant-based alternative)."
            ),
        ]
    assert draft is not None
    return draft, issues, seen


DISLIKE = re.compile(
    r"\b(?:don'?t|do not|didn'?t) (?:like|want|enjoy)|\b(?:hate|dislike)|"
    r"\bsomething (?:else|different)|\bnot (?:a fan|for me)|\bdisgusting|\bgross\b",
    re.IGNORECASE,
)
_SAME_FOOD = {"oatmeal": "oat", "porridge": "oat", "whey": "protein powder"}
_PREP = r"\b(?:dry|raw|cooked|rolled|instant|plain|fresh|chopped|sliced)\b"


def _core(food: str) -> str:
    """A food without preparation words, so "rolled oats" and "oatmeal" compare equal."""
    name = " ".join(re.sub(_PREP, " ", food.lower()).split())
    for word, same in _SAME_FOOD.items():
        if word in name:
            return same
    return name[:-1] if name.endswith("s") and not name.endswith("ss") else name


def same_meal(old: list[FoodItem], new: list[FoodItem]) -> bool:
    """True when at least half of the new meal's foods were already in the old one."""
    before = {_core(i.food) for i in old}
    after = [_core(i.food) for i in new]
    return bool(after) and sum(f in before for f in after) * 2 >= len(after)


def _blocked(seen: list[str], marker: str) -> list[str]:
    return [i for i in seen if marker in i]


def _target_indexes(names: list[str], targets: list[str] | None) -> set[int]:
    if not targets:
        return set()
    wanted = [t.lower().strip() for t in targets if t.strip()]
    return {
        i
        for i, name in enumerate(names)
        if any(t in name.lower() or name.lower() in t for t in wanted)
    }


# ---------------------------------------------------------------------------- recipes
async def recipe_options(
    retriever: HybridRetriever, book: RecipeBook, profile: UserProfile, rules: list[Any]
) -> list[Recipe]:
    """Safe cookbook recipes, the ones the knowledge base ranks best for the user first.

    Retrieval (category "recipes") orders them by meaning — favourite foods, goal, meal
    type; the safety rules then drop any recipe with a forbidden ingredient."""
    likes = ", ".join(profile.favorite_foods[:5]) or "simple foods"
    hits = await _search_all(
        retriever,
        [
            (f"high-protein breakfast recipe with {likes}", SearchFilters(category="recipes")),
            (f"lunch or dinner recipe with {likes}", SearchFilters(category="recipes")),
            ("sweet high-protein snack or dessert recipe", SearchFilters(category="recipes")),
        ],
        top_k=4,
    )
    ranked = [h.file.removeprefix("recipes/").removesuffix(".md") for h in hits]
    safe = {r.id: r for r in book.safe(rules)}
    order = [i for i in ranked if i in safe] + [i for i in safe if i not in ranked]
    return [safe[i] for i in order]


def _use_recipe(
    book: RecipeBook, meal: MealDraft, kcal: int, allowed: dict[str, Recipe]
) -> tuple[list[FoodItem], RecipeUse | None, str | None]:
    """Replace a meal's items with the scaled recipe. Returns (items, recipe, issue)."""
    if not meal.recipe:
        return meal.items, None, None
    recipe = allowed.get(meal.recipe.strip().lower())
    if recipe is None:
        return meal.items, None, f"{meal.name}: recipe '{meal.recipe}' is not in the list"
    if not recipe.fits(kcal):
        return (
            meal.items,
            None,
            (
                f"{meal.name}: recipe '{recipe.id}' ({recipe.per_serving.kcal} kcal) cannot be "
                f"scaled to {kcal} kcal; pick another recipe or a simple meal"
            ),
        )
    items, use = book.scale(recipe, kcal)
    return items, use, None


# ---------------------------------------------------------------------------- meal targets
MIN_MEAL_KCAL = 150


def meal_targets(
    macros: MacroResult,
    n_meals: int,
    current: NutritionPlan | None = None,
    fixed: dict[str, int] | None = None,
) -> list[Meal]:
    """Calories and protein per meal; they always add up to the daily targets exactly.

    Meals do not have to be equal: a meal the user sizes ("pizza night, ~800 kcal") keeps
    that number and the rest of the day is spread over the other meals, in proportion to
    their current size. An uneven split survives later edits (the current plan's sizes
    are the weights), and a new daily target rescales it. A survey build starts even."""
    total, protein = macros.target_kcal, macros.protein_g
    same_shape = current is not None and len(current.meals) == n_meals
    names = [m.name for m in current.meals] if current and same_shape else []
    weights = [max(m.kcal, 1) for m in current.meals] if current and same_shape else [1] * n_meals
    kcal: list[int | None] = [None] * n_meals
    for name, value in (fixed or {}).items():
        for i in _target_indexes(names, [name]):
            kcal[i] = max(int(value), MIN_MEAL_KCAL)
    free = [i for i in range(n_meals) if kcal[i] is None]
    pinned = [i for i in range(n_meals) if kcal[i] is not None]
    room = total - MIN_MEAL_KCAL * len(free)  # every other meal keeps a minimum
    pinned_sum = sum(kcal[i] or 0 for i in pinned)
    if pinned and (pinned_sum > room or not free):
        for i in pinned:
            kcal[i] = round((kcal[i] or 0) * room / pinned_sum)
    remaining = total - sum(kcal[i] or 0 for i in pinned)
    weight = sum(weights[i] for i in free)
    for i in free:
        kcal[i] = round(remaining * weights[i] / weight)
    values = [k or 0 for k in kcal]
    values[(free or pinned)[-1]] += total - sum(values)  # rounding: totals match exactly
    proteins = [round(protein * k / total) for k in values]
    proteins[-1] += protein - sum(proteins)
    pairs = zip(values, proteins, strict=True)
    return [Meal(meal=i + 1, kcal=k, protein_g=p) for i, (k, p) in enumerate(pairs)]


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
    target_meals: list[str] | None = None,
    report: list[str] | None = None,
    book: RecipeBook | None = None,
    meal_kcal: dict[str, int] | None = None,
    user_text: str = "",
) -> NutritionPlan:
    """Build (or edit) the meal plan. On an edit with `target_meals`, every other meal is
    copied unchanged from `current`, so the model cannot drift on meals the user did not
    mention. Blocked foods and repairs are appended to `report`."""
    macros = macros_for(profile)
    n_meals = profile.meals_per_day or 4
    split = meal_targets(macros, n_meals, current, meal_kcal)
    labels = (
        [m.name for m in current.meals]
        if current and len(current.meals) == n_meals
        else [f"meal {i + 1}" for i in range(n_meals)]
    )
    rules = food_rules(profile)
    diet = profile.diet or "omnivore"
    book = book or get_recipe_book()
    chunks, options = await asyncio.gather(
        _search_all(
            retriever,
            [
                (f"best protein sources for a {diet} diet", SearchFilters(category="nutrition")),
                (
                    f"nutrition and meal timing for {profile.goal}",
                    SearchFilters(category="nutrition"),
                ),
            ],
        ),
        recipe_options(retriever, book, profile, rules),
    )
    allowed = {r.id: r for r in options}
    brief = {
        "profile": profile.describe(),
        "daily_targets": macros.model_dump(
            include={"target_kcal", "protein_g", "carbs_g", "fat_g"}
        ),
        "meals": [
            f"{label}: ~{m.kcal} kcal, ~{m.protein_g} g protein"
            for label, m in zip(labels, split, strict=True)
        ],
        "forbidden_foods": [f"{', '.join(r.terms[:12])} ({r.reason})" for r in rules] or "none",
        "favourite_foods": profile.favorite_foods or "not given",
        "cookbook_recipes": [r.summary() for r in options] or "none fit this user",
    }
    request = f"Write the meal plan.\n{json.dumps(brief, indent=1)}"
    keep: dict[int, MealDraft] = {}
    if change and current:
        targets = _target_indexes([m.name for m in current.meals], target_meals)
        if targets and len(current.meals) == n_meals and not meal_kcal:
            keep = {
                i: MealDraft(name=m.name, items=m.items, recipe=m.recipe.id if m.recipe else None)
                for i, m in enumerate(current.meals)
                if i not in targets
            }
        only = (
            "Change ONLY these meals: "
            + ", ".join(current.meals[i].name for i in sorted(targets))
            + ". Copy every other meal exactly."
            if keep
            else "Change only what is needed; keep the rest."
        )
        request += (
            "\n\nThis is an EDIT of the user's current meal plan:\n"
            + json.dumps(
                [
                    {**m.model_dump(include={"name", "items"}), "recipe": m.recipe and m.recipe.id}
                    for m in current.meals
                ]
            )
            + f"\nRequested change: {change}\n{only}"
        )
        if meal_kcal:
            request += (
                "\nThe calories per meal changed (see `meals`): give each meal portions that "
                "fit its new target. Keep the foods of the meals the user did not mention; "
                "only resize them."
            )
            if report is not None:
                report.append(
                    "Calories per meal now: "
                    + ", ".join(f"{lbl} {m.kcal}" for lbl, m in zip(labels, split, strict=True))
                    + f" kcal (daily total unchanged: {macros.target_kcal} kcal)"
                )
    messages: list[BaseMessage] = [
        SystemMessage(MEAL_PROMPT),
        HumanMessage(f"{request}\n\nKnowledge passages:\n{_passages(chunks)}"),
    ]

    def merged(d: MealPlanDraft) -> list[MealDraft]:
        if not keep or len(d.meals) != n_meals:
            return d.meals
        return [keep.get(i, meal) for i, meal in enumerate(d.meals)]

    def resolved(d: MealPlanDraft) -> list[tuple[list[FoodItem], RecipeUse | None, str | None]]:
        return [
            _use_recipe(book, meal, target.kcal, allowed)
            for target, meal in zip(split, merged(d), strict=False)
        ]

    max_recipes = None if change else max(1, n_meals // 2)  # a survey build stays varied
    # The user asked for a recipe: the meals they named (or any meal) must get one if a
    # safe recipe fits their calories; the model cannot answer with loose ingredients.
    wants_recipe = bool(change and re.search(r"\brecipes?\b", change, re.IGNORECASE))
    asked = sorted(set(keep) ^ set(range(n_meals))) if keep else list(range(n_meals))
    fitting = {i: [r.id for r in options if r.fits(split[i].kcal)] for i in asked if i < len(split)}

    # Resizing for a bigger meal: the meals the user did not mention keep their foods
    # (only the portions shrink), so a pizza night does not rewrite the whole day.
    resize_only: dict[int, set[str]] = {}
    if meal_kcal and current and len(current.meals) == n_meals:
        named = _target_indexes(labels, [*meal_kcal, *(target_meals or [])])
        resize_only = {
            i: {item.food.lower() for item in m.items}
            for i, m in enumerate(current.meals)
            if i not in named
        }

    # "I don't like the breakfast": the named meals must really change, not be renamed.
    disliked = (
        [i for i in range(n_meals) if i not in keep]
        if keep and change and DISLIKE.search(f"{change} {user_text}")
        else []
    )

    def check(d: MealPlanDraft) -> list[str]:
        meals = resolved(d)
        problems = [issue for _, _, issue in meals if issue]
        drafts = merged(d)
        for i, foods in resize_only.items():
            if i < len(meals) and {it.food.lower() for it in meals[i][0]} != foods:
                problems.append(
                    f"{labels[i]}: keep exactly the same foods ({', '.join(sorted(foods))}) "
                    "and only change the portions to fit its new calorie target"
                    + (" (keep the same recipe)" if i < len(drafts) and drafts[i].recipe else "")
                )
        for i in disliked:
            if i < len(meals) and current and same_meal(current.meals[i].items, meals[i][0]):
                problems.append(
                    f"{labels[i]}: the user does not like this meal; write a clearly different "
                    "one (different main foods), not the same foods renamed or reordered"
                )
        used = sum(1 for _, recipe, _ in meals if recipe)
        if max_recipes is not None and used > max_recipes:
            problems.append(
                f"{used} meals use a cookbook recipe; use one for at most {max_recipes} meals "
                "and write simple meals for the others"
            )
        missing_recipe = not any(meals[i][1] for i in fitting if i < len(meals))
        if wants_recipe and any(fitting.values()) and missing_recipe:
            names = merged(d)
            problems.append(
                "The user asked for a cookbook recipe but no meal uses one. Set `recipe` "
                "for "
                + " or ".join(
                    f"{names[i].name if i < len(names) else f'meal {i + 1}'} "
                    f"(fits: {', '.join(ids)})"
                    for i, ids in fitting.items()
                    if ids
                )
            )
        return problems + meal_issues([items for items, _, _ in meals], n_meals, rules)

    draft, issues, seen = await _draft(llm, MealPlanDraft, messages, check, attempts)
    if report is not None:
        report.extend(f"Blocked by the safety checks: {i}" for i in _blocked(seen, "forbidden"))

    tips = list(draft.tips[:4])
    meals: list[PlannedMeal] = []
    for target, meal, (raw_items, recipe, _) in zip(
        split, merged(draft), resolved(draft), strict=False
    ):
        items, removed = scrub_items(raw_items, rules)
        if removed:
            tips.append("Removed for your safety: " + ", ".join(removed) + ".")
            if report is not None:
                report.append(f"Removed from {meal.name}: " + ", ".join(removed))
        meals.append(
            PlannedMeal(
                name=meal.name,
                items=items,
                kcal=recipe.kcal if recipe else target.kcal,
                protein_g=recipe.protein_g if recipe else target.protein_g,
                recipe=recipe,
            )
        )
    if report is not None:
        # Name a recipe only for a meal that now uses a different one (or an adapted one on
        # a survey build): an untouched snack must not read as "changed" in the reply.
        before = (
            [m.recipe.id if m.recipe else None for m in current.meals]
            if change and current and len(current.meals) == len(meals)
            else [None] * len(meals)
        )
        for planned, old_id in zip(meals, before, strict=True):
            used = planned.recipe
            if used and used.id != old_id and (change or used.swaps):
                line = f"{planned.name}: Profe recipe {used.title}"
                if used.swaps:
                    line += " — adapted for the user: " + ", ".join(used.swaps)
                report.append(line)
        if wants_recipe and not any(m.recipe for m in meals):
            report.append(
                "No cookbook recipe was used: "
                + (
                    "no Profe recipe fits the user's allergies, diet and dislikes"
                    if not options
                    else "none of the safe recipes fits that meal's calorie target"
                )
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
    report: list[str] | None = None,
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
    draft, issues, seen = await _draft(
        llm, TrainingDraft, messages, lambda d: training_issues(d.days, profile), attempts
    )
    if report is not None:
        report.extend(f"Blocked by the safety checks: {i}" for i in _blocked(seen, "needs a"))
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
