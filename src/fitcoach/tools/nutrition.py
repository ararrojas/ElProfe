"""Deterministic nutrition tools. The LLM never does arithmetic: it calls these.

Formulas
--------
- BMR: Mifflin-St Jeor — 10·kg + 6.25·cm − 5·age + 5 (male) / − 161 (female);
  Katch-McArdle — 370 + 21.6·lean mass (kg) when the body-fat % is known.
- TDEE: BMR × activity factor (1.2 / 1.375 / 1.55 / 1.725 / 1.9).
- Goal: lose_fat −min(500, 20% TDEE) · recomp −min(300, 10% TDEE) · maintain 0 ·
  gain_muscle +300 · strength +150.
- Protein (g/kg): lose_fat 2.2 · recomp 2.2 · maintain 1.6 · gain_muscle 2.0 · strength 1.8.
- Fat: 25% of target kcal (never below 0.6 g/kg). Carbs: the remaining kcal.
- Safety floor: the target never goes below MIN_KCAL_FEMALE / MIN_KCAL_MALE.
"""

from __future__ import annotations

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from fitcoach.config import get_settings
from fitcoach.domain import ActivityLevel, Goal, MacroResult, Sex

ACTIVITY_FACTORS: dict[str, float] = {
    "sedentary": 1.2,
    "light": 1.375,
    "moderate": 1.55,
    "active": 1.725,
    "very_active": 1.9,
}
PROTEIN_G_PER_KG: dict[str, float] = {
    "lose_fat": 2.2,
    "maintain": 1.6,
    "gain_muscle": 2.0,
    "strength": 1.8,
    "recomp": 2.2,
}
FAT_SHARE = 0.25
MIN_FAT_G_PER_KG = 0.6


class MacroInput(BaseModel):
    """Input of `calculate_macros`. Ranges reject impossible values before any math."""

    weight_kg: float = Field(gt=30, lt=300, description="Body weight in kilograms.")
    height_cm: float = Field(gt=120, lt=230, description="Height in centimetres.")
    age: int = Field(ge=16, le=90, description="Age in years.")
    sex: Sex
    activity: ActivityLevel
    goal: Goal
    body_fat_pct: float | None = Field(
        None, ge=3, le=60, description="Optional. If given, Katch-McArdle is used for BMR."
    )


class MealSplitInput(BaseModel):
    target_kcal: int = Field(ge=800, le=6000)
    protein_g: int = Field(ge=20, le=400)
    meals_per_day: int = Field(ge=2, le=6)


class Meal(BaseModel):
    meal: int
    kcal: int
    protein_g: int


class MealSplit(BaseModel):
    meals: list[Meal]


def goal_adjustment(goal: str, tdee: int) -> int:
    if goal == "lose_fat":
        return -min(500, round(tdee * 0.20))
    if goal == "recomp":
        return -min(300, round(tdee * 0.10))
    return {"maintain": 0, "gain_muscle": 300, "strength": 150}[goal]


def compute_macros(data: MacroInput) -> MacroResult:
    settings = get_settings()
    if data.body_fat_pct is not None:
        lean_mass = data.weight_kg * (1 - data.body_fat_pct / 100)
        bmr, formula = 370 + 21.6 * lean_mass, "katch_mcardle"
    else:
        sex_constant = 5 if data.sex == "male" else -161
        bmr = 10 * data.weight_kg + 6.25 * data.height_cm - 5 * data.age + sex_constant
        formula = "mifflin_st_jeor"
    tdee = round(bmr * ACTIVITY_FACTORS[data.activity])
    adjustment = goal_adjustment(data.goal, tdee)
    target = tdee + adjustment

    notes: list[str] = []
    floor = settings.min_kcal_male if data.sex == "male" else settings.min_kcal_female
    floor_applied = target < floor
    if floor_applied:
        notes.append(f"Target raised to the {floor} kcal safety floor.")
        target = floor

    protein = round(data.weight_kg * PROTEIN_G_PER_KG[data.goal])
    fat = max(round(target * FAT_SHARE / 9), round(data.weight_kg * MIN_FAT_G_PER_KG))
    carbs = max(0, round((target - protein * 4 - fat * 9) / 4))
    return MacroResult(
        bmr=round(bmr),
        tdee=tdee,
        adjustment_kcal=adjustment,
        target_kcal=target,
        protein_g=protein,
        fat_g=fat,
        carbs_g=carbs,
        formula=formula,
        floor_applied=floor_applied,
        notes=notes,
    )


def compute_meal_split(data: MealSplitInput) -> MealSplit:
    n = data.meals_per_day
    kcal, protein = data.target_kcal // n, data.protein_g // n
    meals = [Meal(meal=i + 1, kcal=kcal, protein_g=protein) for i in range(n)]
    # Put the rounding remainder in the last meal so totals match exactly.
    meals[-1].kcal += data.target_kcal - kcal * n
    meals[-1].protein_g += data.protein_g - protein * n
    return MealSplit(meals=meals)


async def _calculate_macros(**kwargs: object) -> dict[str, object]:
    return compute_macros(MacroInput.model_validate(kwargs)).model_dump()


async def _split_into_meals(**kwargs: object) -> dict[str, object]:
    return compute_meal_split(MealSplitInput.model_validate(kwargs)).model_dump()


def nutrition_tools() -> list[BaseTool]:
    return [
        StructuredTool.from_function(
            coroutine=_calculate_macros,
            name="calculate_macros",
            description=(
                "Compute BMR, TDEE, daily calorie target and protein/fat/carb grams for a "
                "person and goal (Mifflin-St Jeor). Use it for ANY calorie or macro number."
            ),
            args_schema=MacroInput,
        ),
        StructuredTool.from_function(
            coroutine=_split_into_meals,
            name="split_into_meals",
            description="Split a daily kcal and protein target evenly across N meals.",
            args_schema=MealSplitInput,
        ),
    ]
