"""Intake survey → personalised plan → edits from the chat (scripted LLM, real everything else)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from fitcoach.config import Settings
from fitcoach.domain import FoodItem, IntakeForm, PlannedExercise, TrainingDay, UserProfile
from fitcoach.planning.checks import food_rules, item_violation, meal_issues, training_issues
from fitcoach.rag.retriever import HybridRetriever
from fitcoach.service import ChatService
from fitcoach.tools.nutrition import MacroInput, compute_macros
from tests.fakes import ScriptedChatModel
from tests.test_graph import EMPTY, route, service

INTAKE: dict[str, Any] = {
    "sex": "female",
    "age": 30,
    "height_cm": 165,
    "weight_kg": 62,
    "activity": "light",
    "experience": "beginner",
    "days_per_week": 3,
    "equipment": "bodyweight",
    "goal": "recomp",
    "diet": "vegan",
    "meals_per_day": 3,
    "favorite_foods": ["lentils", "bananas"],
    "allergies": ["peanuts"],
    "medications": ["levothyroxine"],
}


def items(*foods: str) -> list[dict[str, str]]:
    return [{"food": f, "amount": "1 portion"} for f in foods]


def meal_draft(*meals: list[dict[str, str]]) -> dict[str, Any]:
    names = ["Breakfast", "Lunch", "Dinner", "Snack"]
    return {
        "meals": [{"name": names[i], "items": m} for i, m in enumerate(meals)],
        "tips": ["Batch-cook lentils."],
    }


def day(title: str, *exercises: str) -> dict[str, Any]:
    return {
        "title": title,
        "focus": "full body",
        "exercises": [{"name": e, "sets": 3, "reps": "10-15", "rest_s": 90} for e in exercises],
    }


def training_draft(*days: dict[str, Any]) -> dict[str, Any]:
    return {
        "split": "Full body",
        "days": list(days),
        "warmup": "5 min",
        "progression": "Add reps.",
    }


BODYWEIGHT = ("Push-up", "Split squat", "Glute bridge", "Plank")
GOOD_TRAINING = training_draft(
    day("Day 1", *BODYWEIGHT), day("Day 2", *BODYWEIGHT), day("Day 3", *BODYWEIGHT)
)
GOOD_MEALS = meal_draft(
    items("oats", "soy milk", "banana"),
    items("lentils", "rice", "spinach"),
    items("tofu", "quinoa", "broccoli"),
)


# ---------------------------------------------------------------------------- checks
def test_food_rules_cover_allergy_diet_and_dislikes() -> None:
    rules = food_rules(
        UserProfile(allergies=["peanuts", "lactose"], diet="vegetarian", disliked_foods=["kale"])
    )

    def bad(food: str) -> bool:
        return item_violation(FoodItem(food=food, amount="1"), rules) is not None

    assert bad("peanut butter") and bad("Greek yogurt") and bad("chicken breast")
    assert bad("baby kale")
    assert not bad("almond milk") and not bad("tofu") and not bad("butternut squash")


def test_vegan_rules_reject_animal_products() -> None:
    rules = food_rules(UserProfile(diet="vegan"))
    meals = [[FoodItem(food="scrambled eggs", amount="2")], [FoodItem(food="tofu", amount="1")]]
    issues = meal_issues(meals, 3, rules)
    assert any("exactly 3 meals" in i for i in issues)
    assert any("scrambled eggs" in i for i in issues)


def test_equipment_rules() -> None:
    profile = UserProfile(equipment="home_dumbbells", days_per_week=1)
    ex = [
        PlannedExercise(name=n, sets=3, reps="10", rest_s=90)
        for n in ("Barbell back squat", "Dumbbell row", "Push-up")
    ]
    issues = training_issues([TrainingDay(title="D1", focus="x", exercises=ex)], profile)
    assert len(issues) == 1 and "Barbell back squat" in issues[0]


def test_intake_rejects_out_of_range_and_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        IntakeForm.model_validate({**INTAKE, "days_per_week": 9})
    with pytest.raises(ValidationError):
        IntakeForm.model_validate({**INTAKE, "weight_kg": -5})
    with pytest.raises(ValidationError):
        IntakeForm.model_validate({**INTAKE, "favourite_color": "red"})


def test_recomp_and_katch_mcardle() -> None:
    base = {"weight_kg": 80, "height_cm": 180, "age": 30, "sex": "male", "activity": "moderate"}
    r = compute_macros(MacroInput.model_validate({**base, "goal": "recomp", "body_fat_pct": 20}))
    # LBM = 64 kg → BMR = 370 + 21.6·64 = 1752.4 ; TDEE = 2716 ; −min(300, 272)
    assert (r.formula, r.bmr, r.tdee, r.adjustment_kcal) == ("katch_mcardle", 1752, 2716, -272)
    assert r.protein_g == 176  # 2.2 g/kg


# ---------------------------------------------------------------------------- graph
async def test_survey_builds_a_safe_plan(retriever: HybridRetriever, settings: Settings) -> None:
    llm = ScriptedChatModel(
        by_schema={
            "MealPlanDraft": [
                # attempt 1: allergen + not vegan + wrong meal count → feedback
                meal_draft(items("peanut butter toast"), items("chicken", "rice")),
                # attempt 2: still one non-vegan item → removed deterministically
                meal_draft(
                    items("oats", "banana"),
                    items("lentils", "greek yogurt"),
                    items("tofu", "quinoa"),
                ),
            ],
            "TrainingDraft": [
                training_draft(day("Day 1", "Barbell squat", *BODYWEIGHT)),
                training_draft(
                    day("Day 1", *BODYWEIGHT),
                    day("Day 2", "Dumbbell row", *BODYWEIGHT),
                    day("Day 3", *BODYWEIGHT),
                ),
            ],
        }
    )
    svc = service(llm, retriever, settings)
    res = await svc.build_plan("p1", IntakeForm.model_validate(INTAKE))

    assert res.route == ["plan_nutrition", "plan_training", "plan_finalize", "guardrail"]
    assert res.plan is not None and res.plan_changed and res.plan.version == 1
    nutrition, training = res.plan.nutrition, res.plan.training
    foods = [i.food for meal in nutrition.meals for i in meal.items]
    assert "greek yogurt" not in foods and not any("peanut" in f for f in foods)
    assert sum(m.kcal for m in nutrition.meals) == nutrition.macros.target_kcal  # deterministic
    assert nutrition.macros.adjustment_kcal < 0  # recomp = small deficit
    assert len(training.days) == 3
    names = {e.name for d in training.days for e in d.exercises}
    assert names == set(BODYWEIGHT)  # barbell squat and dumbbell row are gone
    assert training.sources and nutrition.sources  # grounded in the knowledge base
    assert "medication_reported" in res.safety_flags and "doctor" in res.answer
    assert res.profile.allergies == ["peanuts"]
    assert llm.exhausted


async def test_chat_edits_the_plan(retriever: HybridRetriever, settings: Settings) -> None:
    llm = ScriptedChatModel(
        by_schema={
            "MealPlanDraft": [GOOD_MEALS, GOOD_MEALS, GOOD_MEALS],  # edit: 2 attempts
            "TrainingDraft": [GOOD_TRAINING],
            "PlanEditScope": [{"nutrition": True, "training": False, "summary": "No more tofu"}],
            "ProfileUpdate": [{"add_disliked_foods": ["tofu"]}],
            "SupervisorDecision": [route("plan_editor", "Replace tofu"), route("synthesizer")],
        },
        chat=["Done — tofu is out, swapped for tempeh."],
    )
    svc = service(llm, retriever, settings)
    await svc.build_plan("p2", IntakeForm.model_validate(INTAKE))
    res = await svc.chat("p2", "I don't like tofu, swap it please")

    assert res.route == ["plan_editor", "synthesizer", "guardrail"]
    assert res.plan is not None and res.plan.version == 2 and res.plan_changed
    assert res.plan.changelog[-1] == "v2: Dinner: removed tofu"  # computed, not LLM-claimed
    assert res.profile.disliked_foods == ["tofu"]
    # GOOD_MEALS still has tofu twice: after the retry, the dislike rule removed it
    assert not any(i.food == "tofu" for m in res.plan.nutrition.meals for i in m.items)
    assert len(res.plan.training.days) == 3  # training untouched
    assert (await svc.plan("p2")).plan == res.plan
    assert llm.exhausted


async def test_edit_without_plan_is_redirected(
    retriever: HybridRetriever, settings: Settings
) -> None:
    llm = ScriptedChatModel(
        structured=[EMPTY, route("plan_editor", "swap oats")], chat=["Fill in the survey first."]
    )
    res = await service(llm, retriever, settings).chat("p3", "swap the oats in my plan")
    assert res.route == ["synthesizer", "guardrail"]
    assert res.plan is None and not res.plan_changed


def test_safe_versions_pass_the_right_rules() -> None:
    def bad(food: str, **profile: Any) -> bool:
        rules = food_rules(UserProfile(**profile))
        return item_violation(FoodItem(food=food, amount="1"), rules) is not None

    assert not bad("lactose-free Greek yogurt", allergies=["lactose"])
    assert bad("lactose-free Greek yogurt", allergies=["milk"])  # still dairy
    assert not bad("gluten-free bread", allergies=["gluten"])
    assert not bad("vegan cheese", diet="vegan") and bad("cheddar cheese", diet="vegan")


async def _planned(
    llm: ScriptedChatModel, svc_settings: Settings, retriever: HybridRetriever
) -> ChatService:
    svc = service(llm, retriever, svc_settings)
    await svc.build_plan("t", IntakeForm.model_validate(INTAKE))
    return svc


async def test_targeted_edit_keeps_other_meals(
    retriever: HybridRetriever, settings: Settings
) -> None:
    drifted = meal_draft(  # the model rewrites every meal, but only Lunch was requested
        items("chia pudding", "mango"),
        items("tempeh", "brown rice", "kale"),
        items("seitan", "potatoes"),
    )
    llm = ScriptedChatModel(
        by_schema={
            "MealPlanDraft": [GOOD_MEALS, drifted],
            "TrainingDraft": [GOOD_TRAINING],
            "PlanEditScope": [
                {"nutrition": True, "training": False, "meals": ["Lunch"], "summary": "x"}
            ],
            "ProfileUpdate": [{}],
            "SupervisorDecision": [route("plan_editor", "New lunch"), route("synthesizer")],
        },
        chat=["Lunch is now tempeh."],
    )
    svc = await _planned(llm, settings, retriever)
    res = await svc.chat("t", "change my lunch")
    assert res.plan is not None
    meals = {m.name: [i.food for i in m.items] for m in res.plan.nutrition.meals}
    assert meals["Lunch"] == ["tempeh", "brown rice", "kale"]
    assert meals["Breakfast"] == ["oats", "soy milk", "banana"]  # untouched
    assert meals["Dinner"] == ["tofu", "quinoa", "broccoli"]  # untouched
    assert res.plan.changelog[-1].startswith("v2: Lunch: added tempeh")


async def test_blocked_request_is_reported_not_claimed(
    retriever: HybridRetriever, settings: Settings
) -> None:
    with_yogurt = meal_draft(
        items("oats", "soy milk", "banana"),
        items("lentils", "rice", "spinach"),
        items("greek yogurt", "honey"),  # vegan user: blocked twice, then removed
    )
    llm = ScriptedChatModel(
        by_schema={
            "MealPlanDraft": [GOOD_MEALS, with_yogurt, GOOD_MEALS],
            "TrainingDraft": [GOOD_TRAINING],
            "PlanEditScope": [
                {"nutrition": True, "training": False, "meals": ["Dinner"], "summary": "yogurt"}
            ],
            "ProfileUpdate": [{}],
            "SupervisorDecision": [route("plan_editor", "Yogurt for dinner"), route("synthesizer")],
        },
        chat=["Yogurt isn't vegan, so nothing changed."],
    )
    svc = await _planned(llm, settings, retriever)
    res = await svc.chat("t", "I want greek yogurt for dinner")
    assert res.plan is not None and res.plan.version == 1 and not res.plan_changed
    writer_prompt = str(llm.prompts[-1][-1].content)
    assert "NO change was applied" in writer_prompt
    assert "greek yogurt" in writer_prompt and "vegan diet" in writer_prompt
    assert "asked for 'yogurt', which conflicts with their vegan diet" in writer_prompt
