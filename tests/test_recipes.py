"""The cookbook: computed macros, portion scaling, safety filtering and planner use."""

from __future__ import annotations

from typing import Any

from fitcoach.domain import IntakeForm, NutritionPlan, UserProfile
from fitcoach.planning.checks import food_rules
from fitcoach.planning.generators import plan_nutrition, recipe_options
from fitcoach.rag.retriever import HybridRetriever, SearchFilters
from fitcoach.recipes import RecipeBook, get_recipe_book
from tests.fakes import ScriptedChatModel
from tests.test_plan import INTAKE, items

OMNIVORE = {**INTAKE, "diet": "omnivore", "allergies": [], "favorite_foods": ["chicken"]}


def profile(**changes: Any) -> UserProfile:
    return IntakeForm.model_validate({**OMNIVORE, **changes}).to_profile()


def ids(book: RecipeBook, p: UserProfile) -> set[str]:
    return {r.id for r in book.safe(food_rules(p))}


def test_macros_are_computed_from_the_ingredient_table() -> None:
    book = get_recipe_book()
    assert len(book.recipes) == 9
    toast = book.get("protein-french-toast")
    assert toast is not None
    # 180 g egg whites + 70 g bread + 20 g whey + 30 g syrup, per the table
    expected = 0.52 * 180 + 2.65 * 70 + 3.70 * 20 + 0.20 * 30
    assert abs(toast.per_serving.kcal - expected) <= 1
    brownie = book.get("chocolate-sweet-potato-brownie")
    assert brownie is not None and brownie.servings == 2  # macros are per serving
    assert all(c.meta.category == "recipes" for c in book.chunks())


def test_scaling_hits_the_meal_target() -> None:
    book = get_recipe_book()
    pizza = book.get("high-protein-chicken-pizza")
    assert pizza is not None
    items_, use = book.scale(pizza, 720)
    assert abs(use.kcal - 720) / 720 < 0.05  # grams rounded, macros recomputed
    assert use.servings == round(720 / pizza.per_serving.kcal, 2)
    assert any(i.amount == "to taste" for i in items_)  # spices carry no calories
    assert not pizza.fits(200) and not pizza.fits(1500)  # outside 0.5x-2x is refused
    cheesecake = book.get("protein-cheesecake")
    assert cheesecake is not None
    amounts = {i.food: i.amount for i in book.scale(cheesecake, cheesecake.per_serving.kcal)[0]}
    assert amounts["whole egg"] == "0.5 egg (25 g)"  # household units, per serving


def test_unsafe_recipes_are_filtered_out() -> None:
    book = get_recipe_book()
    lactose = ids(book, profile(allergies=["lactose"]))
    assert "protein-cheesecake" not in lactose and "chocolate-protein-ice-cream" not in lactose
    veggie = ids(book, profile(diet="vegetarian"))
    assert not veggie & {"crispy-chicken-burger", "cheeseburger-bowl", "high-protein-chicken-pizza"}
    gluten = ids(book, profile(allergies=["gluten"]))
    assert "crispy-chicken-burger" not in gluten  # cornflakes: barley malt (hidden allergen)
    assert "protein-french-toast" not in gluten
    assert ids(book, profile(diet="vegan")) == set()  # every recipe has egg or dairy
    assert "crispy-chicken-burger" not in ids(book, profile(disliked_foods=["chicken"]))


async def test_recipes_are_retrieved_from_the_knowledge_base(retriever: HybridRetriever) -> None:
    book = get_recipe_book()
    await retriever.index(book.chunks())
    hits = await retriever.search("chicken pizza", SearchFilters(category="recipes"), top_k=3)
    assert hits and all(h.category == "recipes" for h in hits)
    options = await recipe_options(retriever, book, profile(), food_rules(profile()))
    assert len(options) == 9  # all safe for an omnivore, best matches first


def meals_with(dinner: dict[str, Any]) -> dict[str, Any]:
    return {
        "meals": [
            {"name": "Breakfast", "items": items("oats", "banana")},
            {"name": "Lunch", "items": items("rice", "lentils")},
            {"name": "Dinner", **dinner},
        ],
        "tips": ["Prep ahead."],
    }


async def run(llm: ScriptedChatModel, p: UserProfile, retriever: HybridRetriever) -> NutritionPlan:
    return await plan_nutrition(llm, retriever, p, attempts=2)


async def test_planner_scales_a_recipe_into_a_meal(retriever: HybridRetriever) -> None:
    pizza = {"items": items("pizza"), "recipe": "high-protein-chicken-pizza"}
    llm = ScriptedChatModel(by_schema={"MealPlanDraft": [meals_with(pizza)]})
    plan = await run(llm, profile(), retriever)
    dinner = plan.meals[2]
    assert dinner.recipe is not None and dinner.recipe.title == "High-Protein Chicken Pizza"
    assert "cooked chicken breast" in [i.food for i in dinner.items]
    assert dinner.kcal == dinner.recipe.kcal  # the real numbers of the scaled recipe
    target = plan.macros.target_kcal // 3
    assert abs(dinner.kcal - target) / target < 0.08
    assert dinner.recipe.steps


async def test_unsafe_recipe_is_rejected_and_replaced(retriever: HybridRetriever) -> None:
    pizza = {"items": items("pizza"), "recipe": "high-protein-chicken-pizza"}
    lentils = {"items": items("lentil curry", "rice")}
    llm = ScriptedChatModel(by_schema={"MealPlanDraft": [meals_with(pizza), meals_with(lentils)]})
    plan = await run(llm, profile(diet="vegetarian"), retriever)
    assert plan.meals[2].recipe is None
    assert [i.food for i in plan.meals[2].items] == ["lentil curry", "rice"]
    assert llm.exhausted  # the chicken recipe was sent back once


async def test_survey_build_limits_recipes_to_half_the_meals(retriever: HybridRetriever) -> None:
    def all_recipes(n: int) -> dict[str, Any]:
        recipes = ["protein-french-toast", "cheeseburger-bowl", "crispy-chicken-burger"]
        names = ["Breakfast", "Lunch", "Dinner"]
        return {
            "meals": [
                {"name": names[i], "items": items("x"), "recipe": recipes[i] if i < n else None}
                for i in range(3)
            ],
            "tips": [],
        }

    llm = ScriptedChatModel(by_schema={"MealPlanDraft": [all_recipes(3), {**all_recipes(1)}]})
    plan = await run(llm, profile(), retriever)
    assert sum(1 for m in plan.meals if m.recipe) == 1  # 3 of 3 was sent back
    assert llm.exhausted
