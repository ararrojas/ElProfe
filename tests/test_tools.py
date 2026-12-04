from __future__ import annotations

import pytest
from pydantic import ValidationError

from fitcoach.agents.specialist import execute_tool
from fitcoach.tools.nutrition import (
    MacroInput,
    MealSplitInput,
    compute_macros,
    compute_meal_split,
    nutrition_tools,
)
from fitcoach.tools.training import OneRepMaxInput, compute_one_rep_max

REFERENCE = {
    "weight_kg": 78,
    "height_cm": 175,
    "age": 28,
    "sex": "male",
    "activity": "moderate",
    "goal": "gain_muscle",
}


def test_mifflin_st_jeor_reference_case() -> None:
    # BMR = 10·78 + 6.25·175 − 5·28 + 5 = 1738.75 ; TDEE = 1738.75 × 1.55 = 2695.06
    result = compute_macros(MacroInput.model_validate(REFERENCE))
    assert result.bmr == 1739
    assert result.tdee == 2695
    assert result.adjustment_kcal == 300
    assert result.target_kcal == 2995
    assert result.protein_g == 156  # 2.0 g/kg
    assert result.fat_g == 83  # 25% of kcal / 9
    assert result.carbs_g == 406
    assert not result.floor_applied


def test_macros_add_up_to_target() -> None:
    r = compute_macros(MacroInput.model_validate(REFERENCE))
    assert abs(r.protein_g * 4 + r.fat_g * 9 + r.carbs_g * 4 - r.target_kcal) <= 4


def test_female_fat_loss_deficit_capped() -> None:
    r = compute_macros(
        MacroInput(
            weight_kg=62, height_cm=165, age=35, sex="female", activity="light", goal="lose_fat"
        )
    )
    # BMR = 620 + 1031.25 − 175 − 161 = 1315.25 ; TDEE = 1808.47 → 1808 ; −min(500, 362)
    assert (r.bmr, r.tdee, r.adjustment_kcal, r.target_kcal) == (1315, 1808, -362, 1446)
    assert r.protein_g == 136  # 2.2 g/kg


def test_safety_floor_is_applied() -> None:
    r = compute_macros(
        MacroInput(
            weight_kg=45, height_cm=150, age=70, sex="female", activity="sedentary", goal="lose_fat"
        )
    )
    assert r.target_kcal == 1200
    assert r.floor_applied
    assert r.notes


@pytest.mark.parametrize(
    ("field", "value"),
    [("weight_kg", -5), ("height_cm", 50), ("age", 12), ("sex", "other"), ("goal", "bulk")],
)
def test_macro_input_rejects_impossible_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        MacroInput.model_validate({**REFERENCE, field: value})


async def test_tool_validation_error_is_returned_as_data() -> None:
    tool = nutrition_tools()[0]
    record = await execute_tool(tool, {**REFERENCE, "weight_kg": -5})
    assert not record.ok
    assert record.result["error"] == "invalid_arguments"
    assert record.result["details"][0]["field"] == "weight_kg"


async def test_tool_success_returns_dict() -> None:
    record = await execute_tool(nutrition_tools()[0], REFERENCE)
    assert record.ok and record.result["target_kcal"] == 2995


def test_meal_split_totals_match() -> None:
    split = compute_meal_split(MealSplitInput(target_kcal=2995, protein_g=156, meals_per_day=4))
    assert sum(m.kcal for m in split.meals) == 2995
    assert sum(m.protein_g for m in split.meals) == 156


def test_one_rep_max_epley() -> None:
    r = compute_one_rep_max(OneRepMaxInput(weight_kg=100, reps=5))
    assert r.one_rep_max_kg == 116.7
    assert {load.reps: load.weight_kg for load in r.loads}[5] == 102.5
