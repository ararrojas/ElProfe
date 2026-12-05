"""FitCoach's own cookbook: recipes with macros computed by code and portions scaled to a meal.

Each recipe is a Markdown file in `data/recipes/` with YAML front matter (title, meal types,
servings, structured ingredients) and the steps as the body. Macros are never typed by
hand: they are computed from `data/ingredients.yaml` (nutrition facts per 100 g), so a
recipe and the plan that uses it always agree.

The planner uses a recipe for a meal by scaling every ingredient to that meal's calorie
target (factor 0.5-2.0), after the same allergy / diet / dislike rules as the rest of the
plan. The recipes are also indexed in Qdrant (category "recipes") so the assistant can
retrieve them by meaning ("a sweet high-protein snack").
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from fitcoach.domain import FoodItem, RecipeUse
from fitcoach.planning.checks import Rule
from fitcoach.rag.corpus import Chunk, DocMeta, split_front_matter

MealType = Literal["breakfast", "lunch", "dinner", "snack", "dessert"]
MIN_SCALE, MAX_SCALE = 0.5, 2.0


class Nutrients(BaseModel):
    kcal: float
    protein: float
    carbs: float
    fat: float
    unit_g: float | None = None  # weight of one household unit (an egg, a slice)
    unit: str | None = None
    contains: list[str] = Field(default_factory=list)  # hidden allergens
    swaps: list[str] = Field(default_factory=list)  # safe alternatives, in order


class Ingredient(BaseModel):
    food: str
    grams: float | None = None  # None = "to taste" (spices, sweetener, spray): no calories
    unit: Literal["g", "ml"] = "g"


class Macros(BaseModel):
    kcal: int
    protein_g: int
    carbs_g: int
    fat_g: int


class Recipe(BaseModel):
    id: str
    title: str
    meal_types: list[MealType]
    taste: Literal["sweet", "savory"]
    servings: int = Field(ge=1)
    ingredients: list[Ingredient]
    steps: list[str]
    per_serving: Macros
    swaps: list[str] = Field(default_factory=list)  # "greek yogurt 0% → soy yogurt"

    def summary(self) -> str:
        m = self.per_serving
        return (
            f"{self.id}: {self.title} ({', '.join(self.meal_types)}, {self.taste}) — "
            f"{m.kcal} kcal, {m.protein_g} g protein per serving"
            + (f"; adapted for this user: {', '.join(self.swaps)}" if self.swaps else "")
        )

    def fits(self, kcal: int) -> bool:
        return MIN_SCALE <= kcal / max(self.per_serving.kcal, 1) <= MAX_SCALE


def _round_grams(grams: float) -> int:
    return round(grams) if grams < 20 else int(5 * round(grams / 5))


class RecipeBook:
    def __init__(self, recipes: list[Recipe], facts: dict[str, Nutrients]):
        self.recipes = {r.id: r for r in recipes}
        self.facts = facts

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, recipes_dir: Path, facts_file: Path) -> RecipeBook:
        raw = yaml.safe_load(facts_file.read_text(encoding="utf-8")) or {}
        raw = {str(name).lower(): dict(v) for name, v in raw.items()}
        for value in raw.values():  # `like: other` copies the other's facts
            if base := value.pop("like", None):
                value.update({**raw[base.lower()], "swaps": [], **value})
        facts = {name: Nutrients.model_validate(v) for name, v in raw.items()}
        missing = [s for f in facts.values() for s in f.swaps if s.lower() not in facts]
        if missing:
            raise ValueError(f"swaps without nutrition facts in {facts_file.name}: {missing}")
        recipes = [_parse(path, facts) for path in sorted(recipes_dir.glob("*.md"))]
        return cls(recipes, facts)

    def get(self, recipe_id: str | None) -> Recipe | None:
        return self.recipes.get((recipe_id or "").strip().lower())

    # ------------------------------------------------------------------ safety
    def _breaks(self, food: str, rules: list[Rule]) -> str | None:
        fact = self.facts.get(food.lower())
        for part in [food, *(fact.contains if fact else [])]:
            for rule in rules:
                if term := rule.violates(part):
                    return f"{term} ({rule.reason})"
        return None

    def violation(self, recipe: Recipe, rules: list[Rule]) -> str | None:
        """The first rule the recipe breaks as written, checked ingredient by ingredient."""
        for ing in recipe.ingredients:
            if problem := self._breaks(ing.food, rules):
                return f"{recipe.title} has {ing.food}: {problem}"
        return None

    def adapt(self, recipe: Recipe, rules: list[Rule]) -> Recipe | None:
        """The recipe made safe for these rules, or None if an ingredient has no safe swap.

        A forbidden ingredient is replaced by its first safe alternative from the table
        (e.g. lactose-free Greek yogurt for a lactose intolerance, soy yogurt for a milk
        allergy); the macros are recomputed with the swapped ingredients."""
        ingredients: list[Ingredient] = []
        swaps: list[str] = []
        for ing in recipe.ingredients:
            if not self._breaks(ing.food, rules):
                ingredients.append(ing)
                continue
            fact = self.facts.get(ing.food.lower())
            swap = next(
                (s for s in (fact.swaps if fact else []) if not self._breaks(s, rules)), None
            )
            if swap is None:
                return None
            ingredients.append(ing.model_copy(update={"food": swap}))
            swaps.append(f"{ing.food} → {swap}")
        if not swaps:
            return recipe
        per = _per_serving(ingredients, recipe.servings, self.facts)
        return recipe.model_copy(
            update={"ingredients": ingredients, "swaps": swaps, "per_serving": per}
        )

    def safe(self, rules: list[Rule]) -> list[Recipe]:
        """Every recipe this user can eat, adapted with safe swaps where needed."""
        adapted = (self.adapt(r, rules) for r in self.recipes.values())
        return [r for r in adapted if r is not None]

    # ------------------------------------------------------------------ scaling
    def scale(self, recipe: Recipe, kcal_target: int) -> tuple[list[FoodItem], RecipeUse]:
        """Scale one serving to the meal's calorie target; macros recomputed from grams."""
        factor = kcal_target / max(recipe.per_serving.kcal, 1)
        factor = min(max(factor, MIN_SCALE), MAX_SCALE)
        items: list[FoodItem] = []
        scaled: list[tuple[Ingredient, float]] = []
        for ing in recipe.ingredients:
            if ing.grams is None:
                items.append(FoodItem(food=ing.food, amount="to taste"))
                continue
            grams = _round_grams(ing.grams / recipe.servings * factor)
            scaled.append((ing, grams))
            items.append(FoodItem(food=ing.food, amount=self._amount(ing, grams)))
        m = _macros(scaled, self.facts)
        use = RecipeUse(
            id=recipe.id,
            title=recipe.title,
            steps=recipe.steps,
            servings=round(factor, 2),
            kcal=m.kcal,
            protein_g=m.protein_g,
            carbs_g=m.carbs_g,
            fat_g=m.fat_g,
            swaps=recipe.swaps,
        )
        return items, use

    def _amount(self, ing: Ingredient, grams: float) -> str:
        fact = self.facts[ing.food.lower()]
        amount = f"{grams:g} {ing.unit}"
        if fact.unit_g and fact.unit:
            count = round(grams / fact.unit_g * 2) / 2  # nearest half unit
            plural = "" if count <= 1 else ("es" if fact.unit.endswith("sh") else "s")
            amount = f"{count:g} {fact.unit}{plural} ({amount})"
        return amount

    # ------------------------------------------------------------------ RAG
    def chunks(self) -> list[Chunk]:
        """One chunk per recipe (short enough), with ingredients, macros and steps."""
        out: list[Chunk] = []
        for r in self.recipes.values():
            m = r.per_serving
            ingredients = "\n".join(
                f"- {i.food}" + (f": {i.grams:g} {i.unit}" if i.grams else " (to taste)")
                for i in r.ingredients
            )
            steps = "\n".join(f"{n}. {s}" for n, s in enumerate(r.steps, 1))
            text = (
                f"Recipe for {', '.join(r.meal_types)} ({r.taste}), {r.servings} serving(s). "
                f"Per serving: {m.kcal} kcal, {m.protein_g} g protein, {m.carbs_g} g carbs, "
                f"{m.fat_g} g fat.\nIngredients:\n{ingredients}\nSteps:\n{steps}"
            )
            file = f"recipes/{r.id}.md"
            meta = DocMeta(title=r.title, category="recipes")
            digest = hashlib.sha1(f"{file}|{text}".encode()).hexdigest()
            out.append(Chunk(id=digest, file=file, section=r.title, text=text, meta=meta))
        return out


def _macros(scaled: list[tuple[Ingredient, float]], facts: dict[str, Nutrients]) -> Macros:
    total = {"kcal": 0.0, "protein": 0.0, "carbs": 0.0, "fat": 0.0}
    for ing, grams in scaled:
        fact = facts[ing.food.lower()]
        for key in total:
            total[key] += getattr(fact, key) * grams / 100
    return Macros(
        kcal=round(total["kcal"]),
        protein_g=round(total["protein"]),
        carbs_g=round(total["carbs"]),
        fat_g=round(total["fat"]),
    )


class _RecipeFile(BaseModel):
    title: str
    meal_types: list[MealType]
    taste: Literal["sweet", "savory"]
    servings: int = 1
    ingredients: list[Ingredient]

    @model_validator(mode="after")
    def _has_food(self) -> _RecipeFile:
        if not any(i.grams for i in self.ingredients):
            raise ValueError("a recipe needs at least one weighed ingredient")
        return self


def _parse(path: Path, facts: dict[str, Nutrients]) -> Recipe:
    meta, body = split_front_matter(path.read_text(encoding="utf-8"))
    data = _RecipeFile.model_validate(meta)
    unknown = [i.food for i in data.ingredients if i.grams and i.food.lower() not in facts]
    if unknown:
        raise ValueError(f"{path.name}: no nutrition facts for {unknown} in ingredients.yaml")
    steps = [
        line.split(".", 1)[1].strip() if line[:1].isdigit() and "." in line else line.strip()
        for line in body.splitlines()
        if line.strip()
    ]
    per = _per_serving(data.ingredients, data.servings, facts)
    return Recipe(id=path.stem, steps=steps, per_serving=per, **data.model_dump())


def _per_serving(
    ingredients: list[Ingredient], servings: int, facts: dict[str, Nutrients]
) -> Macros:
    total = _macros([(i, i.grams) for i in ingredients if i.grams], facts)
    return Macros(
        kcal=round(total.kcal / servings),
        protein_g=round(total.protein_g / servings),
        carbs_g=round(total.carbs_g / servings),
        fat_g=round(total.fat_g / servings),
    )


@lru_cache
def get_recipe_book() -> RecipeBook:
    from fitcoach.config import get_settings

    settings = get_settings()
    return RecipeBook.load(settings.recipes_dir, settings.ingredients_file)
