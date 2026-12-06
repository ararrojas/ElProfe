"""The cookbook: computed macros, portion scaling, safety filtering and planner use."""

from __future__ import annotations

from typing import Any

from profe.domain import IntakeForm, NutritionPlan, UserProfile
from profe.planning.checks import food_rules
from profe.planning.generators import plan_nutrition, recipe_options
from profe.rag.retriever import HybridRetriever, SearchFilters
from profe.recipes import RecipeBook, get_recipe_book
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


def test_recipes_are_adapted_or_filtered_out() -> None:
    book = get_recipe_book()
    lactose = {r.id: r for r in book.safe(food_rules(profile(allergies=["lactose"])))}
    assert len(lactose) == 9  # every recipe adapted, none dropped
    cheesecake = lactose["protein-cheesecake"]
    assert "lactose-free greek yogurt 0%" in [i.food for i in cheesecake.ingredients]
    assert "greek yogurt 0% → lactose-free greek yogurt 0%" in cheesecake.swaps
    burger = lactose["crispy-chicken-burger"]
    assert "brioche burger bun → dairy-free burger bun" in burger.swaps  # hidden milk
    milk = {r.id: r for r in book.safe(food_rules(profile(allergies=["milk"])))}
    assert "greek yogurt 0% → soy yogurt" in milk["protein-cheesecake"].swaps  # not lactose-free
    assert milk["protein-cheesecake"].per_serving != cheesecake.per_serving  # recomputed
    gluten = {r.id: r for r in book.safe(food_rules(profile(allergies=["gluten"])))}
    assert "cornflakes → gluten-free cornflakes" in gluten["crispy-chicken-burger"].swaps
    assert "chocolate-sweet-potato-brownie" in gluten  # coconut flour/oats need no swap
    veggie = ids(book, profile(diet="vegetarian"))
    assert not veggie & {"crispy-chicken-burger", "cheeseburger-bowl", "high-protein-chicken-pizza"}
    assert ids(book, profile(diet="vegan")) == {"chocolate-protein-ice-cream"}  # eggs: no swap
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


async def test_requested_recipe_is_enforced_and_adapted(retriever: HybridRetriever) -> None:
    """The live bug: 'a fun recipe for the snack' with a lactose intolerance gave loose
    ingredients. Now the recipe is adapted (lactose-free) and the model must use one."""
    p = profile(allergies=["lactose"], meals_per_day=3)
    current = await run(
        ScriptedChatModel(by_schema={"MealPlanDraft": [meals_with({"items": items("rice")})]}),
        p,
        retriever,
    )
    loose = meals_with({"items": items("protein powder", "banana")})
    pancakes = meals_with(
        {"items": items("pancakes"), "recipe": "chocolate-brownie-protein-pancakes"}
    )
    llm = ScriptedChatModel(by_schema={"MealPlanDraft": [loose, pancakes]})
    report: list[str] = []
    plan = await plan_nutrition(
        llm, retriever, p, 2, "give me a fun recipe for dinner", current, ["Dinner"], report
    )
    recipe = plan.meals[2].recipe
    assert recipe is not None and recipe.title == "Chocolate Brownie Protein Pancakes"
    assert "lactose-free chocolate whey isolate" in [i.food for i in plan.meals[2].items]
    assert any("adapted for the user" in line for line in report)
    assert llm.exhausted  # the loose-ingredient draft was sent back


async def test_no_recipe_is_reported_honestly(retriever: HybridRetriever) -> None:
    # vegan + soy allergy: the only vegan recipe needs soy yogurt and soy milk → none left
    p = profile(diet="vegan", allergies=["soy"], meals_per_day=3)
    simple = meals_with({"items": items("lentils")})
    current = await run(ScriptedChatModel(by_schema={"MealPlanDraft": [simple]}), p, retriever)
    llm = ScriptedChatModel(by_schema={"MealPlanDraft": [simple]})
    report: list[str] = []
    await plan_nutrition(llm, retriever, p, 2, "a recipe for dinner", current, ["Dinner"], report)
    assert any("No cookbook recipe was used" in line for line in report)


async def test_disliked_meal_is_really_replaced_and_kept_recipes_not_reported(
    retriever: HybridRetriever,
) -> None:
    """The live bug: "I don't like the breakfast" gave the same foods renamed (oatmeal →
    oats) and the reply claimed the untouched snack recipe as a change."""
    p = profile(meals_per_day=3)
    pancakes = {"items": items("pancakes"), "recipe": "chocolate-brownie-protein-pancakes"}
    current = await run(
        ScriptedChatModel(by_schema={"MealPlanDraft": [meals_with(pancakes)]}), p, retriever
    )
    renamed = {
        "meals": [
            {"name": "Breakfast", "items": items("oatmeal", "bananas")},
            *meals_with(pancakes)["meals"][1:],
        ],
        "tips": [],
    }
    eggs = {
        "meals": [
            {"name": "Breakfast", "items": items("scrambled eggs", "wholegrain toast", "berries")},
            *meals_with(pancakes)["meals"][1:],
        ],
        "tips": [],
    }
    llm = ScriptedChatModel(by_schema={"MealPlanDraft": [renamed, eggs]})
    report: list[str] = []
    plan = await plan_nutrition(
        llm, retriever, p, 2, "Change the breakfast", current, ["Breakfast"], report,
        user_text="i don't like the breakfast",
    )  # fmt: skip
    assert [i.food for i in plan.meals[0].items] == [
        "scrambled eggs",
        "wholegrain toast",
        "berries",
    ]
    assert plan.meals[2].recipe is not None  # the dinner recipe is kept...
    assert not any("Profe recipe" in line for line in report)  # ...and not claimed as new
    assert llm.exhausted  # the renamed breakfast was sent back
