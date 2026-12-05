"""Domain contracts shared by agents, tools and the API.

The LangGraph state stores these as plain dicts (JSON-friendly for the Redis
checkpointer); they are validated with these models at every boundary.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Sex = Literal["male", "female"]
ActivityLevel = Literal["sedentary", "light", "moderate", "active", "very_active"]
Goal = Literal["lose_fat", "maintain", "gain_muscle", "strength", "recomp"]
PlanGoal = Literal["gain_muscle", "lose_fat", "recomp"]
Experience = Literal["beginner", "intermediate", "advanced"]
Equipment = Literal["gym", "home_dumbbells", "bodyweight"]
Diet = Literal["omnivore", "vegetarian", "vegan", "pescatarian"]
AgentName = Literal["coach", "nutrition", "plan_editor"]
FoodName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=40)]
FoodList = Annotated[list[FoodName], Field(max_length=15)]

REQUIRED_FOR_MACROS: tuple[str, ...] = (
    "weight_kg",
    "height_cm",
    "age",
    "sex",
    "activity",
    "goal",
)


class UserProfile(BaseModel):
    """What we know about the user. Every field is optional: it fills in over the chat."""

    model_config = ConfigDict(extra="forbid")

    weight_kg: float | None = Field(None, gt=30, lt=300)
    height_cm: float | None = Field(None, gt=120, lt=230)
    age: int | None = Field(None, ge=16, le=90)
    sex: Sex | None = None
    activity: ActivityLevel | None = None
    goal: Goal | None = None
    experience: Experience | None = None
    days_per_week: int | None = Field(None, ge=1, le=7)
    body_fat_pct: float | None = Field(None, ge=3, le=60)
    equipment: Equipment | None = None
    diet: Diet | None = None
    meals_per_day: int | None = Field(None, ge=2, le=6)
    favorite_foods: FoodList = Field(default_factory=list)
    disliked_foods: FoodList = Field(default_factory=list)
    allergies: FoodList = Field(default_factory=list)
    medications: FoodList = Field(default_factory=list)
    injuries: str | None = Field(None, max_length=300)

    def missing_for_macros(self) -> list[str]:
        return [name for name in REQUIRED_FOR_MACROS if getattr(self, name) is None]

    def describe(self) -> str:
        known = {k: v for k, v in self.model_dump().items() if v not in (None, [], "")}
        parts = [f"{k}={', '.join(v) if isinstance(v, list) else v}" for k, v in known.items()]
        return "; ".join(parts) or "nothing yet"


class ProfileUpdate(BaseModel):
    """Structured output of the profile extractor (only what the user just stated)."""

    weight_kg: float | None = Field(None, description="Body weight in kg (convert lb → kg).")
    height_cm: float | None = Field(None, description="Height in cm (convert ft/in → cm).")
    age: int | None = Field(None, description="Age in years.")
    sex: Sex | None = None
    activity: ActivityLevel | None = Field(
        None,
        description=(
            "sedentary (desk job, no exercise), light (1-3 sessions/week), moderate "
            "(3-5), active (6-7), very_active (hard daily training or physical job)."
        ),
    )
    goal: Goal | None = Field(
        None,
        description=(
            "lose_fat, maintain, gain_muscle (hypertrophy), strength, or recomp (lose fat "
            "and build muscle at the same time)."
        ),
    )
    experience: Experience | None = Field(None, description="Training experience level.")
    days_per_week: int | None = Field(None, description="Days per week available to train.")
    body_fat_pct: float | None = Field(None, description="Body fat percentage, if stated.")
    equipment: Equipment | None = Field(
        None, description="gym, home_dumbbells or bodyweight (where they train)."
    )
    diet: Diet | None = Field(None, description="omnivore, vegetarian, vegan or pescatarian.")
    meals_per_day: int | None = Field(None, description="Meals per day they want.")
    add_allergies: list[str] = Field(default_factory=list, description="New food allergies.")
    add_disliked_foods: list[str] = Field(
        default_factory=list, description="Foods they say they dislike or want removed."
    )
    add_favorite_foods: list[str] = Field(
        default_factory=list, description="Foods they say they like or want added."
    )


class MacroResult(BaseModel):
    bmr: int = Field(description="Basal metabolic rate (kcal/day).")
    tdee: int = Field(description="Total daily energy expenditure (kcal/day).")
    adjustment_kcal: int = Field(description="Calories added/removed for the goal.")
    target_kcal: int
    protein_g: int
    fat_g: int
    carbs_g: int
    formula: Literal["mifflin_st_jeor", "katch_mcardle"] = "mifflin_st_jeor"
    floor_applied: bool = Field(False, description="True if target was raised to the safety floor.")
    notes: list[str] = Field(default_factory=list)


class Source(BaseModel):
    file: str
    section: str
    score: float


class Contribution(BaseModel):
    """What a specialist adds to the shared state in one call."""

    agent: AgentName
    instruction: str
    content: str
    tools_used: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


class IntakeForm(BaseModel):
    """The onboarding survey. Everything the planner needs, validated before any LLM call."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    sex: Sex
    age: int = Field(ge=16, le=90)
    height_cm: float = Field(gt=120, lt=230)
    weight_kg: float = Field(gt=30, lt=300)
    body_fat_pct: float | None = Field(None, ge=3, le=60, description="Optional, if known.")
    activity: ActivityLevel = Field(description="Daily activity outside the planned workouts.")
    experience: Experience
    days_per_week: int = Field(ge=2, le=6)
    equipment: Equipment
    goal: PlanGoal
    diet: Diet = "omnivore"
    meals_per_day: int = Field(4, ge=2, le=6)
    favorite_foods: FoodList = Field(default_factory=list)
    disliked_foods: FoodList = Field(default_factory=list)
    allergies: FoodList = Field(default_factory=list)
    medications: FoodList = Field(default_factory=list)
    injuries: str | None = Field(None, max_length=300)

    def to_profile(self) -> UserProfile:
        return UserProfile.model_validate(self.model_dump())

    def summary(self) -> str:
        """The user-visible chat message that represents a submitted survey."""
        return "Here is my intake survey — please build my plan. " + self.to_profile().describe()


# ---------------------------------------------------------------------------- plan
class FoodItem(BaseModel):
    food: str = Field(description="Food name, e.g. 'chicken breast' or 'oats'.")
    amount: str = Field(description="Portion with unit, e.g. '150 g cooked' or '1 cup'.")


class RecipeUse(BaseModel):
    """A cookbook recipe scaled to one meal; macros recomputed from the scaled grams."""

    id: str
    title: str
    steps: list[str]
    servings: float = Field(description="Portion of one recipe serving, e.g. 1.25.")
    kcal: int
    protein_g: int
    carbs_g: int
    fat_g: int
    swaps: list[str] = Field(
        default_factory=list, description="Ingredients swapped for the user's safety."
    )


class PlannedMeal(BaseModel):
    name: str
    items: list[FoodItem]
    kcal: int = Field(description="Target for this meal (from the deterministic split).")
    protein_g: int
    recipe: RecipeUse | None = None


class NutritionPlan(BaseModel):
    macros: MacroResult
    meals: list[PlannedMeal]
    tips: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


class PlannedExercise(BaseModel):
    name: str
    sets: int
    reps: str = Field(description="Reps or range, e.g. '8-10' or '30 s'.")
    rest_s: int = Field(description="Rest between sets in seconds.")
    notes: str = ""


class TrainingDay(BaseModel):
    title: str = Field(description="e.g. 'Day 1 — Upper body'.")
    focus: str = Field(description="Main muscle groups or theme of the day.")
    exercises: list[PlannedExercise]


class TrainingPlan(BaseModel):
    split: str = Field(description="Name of the weekly split, e.g. 'Upper / Lower, 4 days'.")
    days: list[TrainingDay]
    warmup: str
    progression: str
    sources: list[Source] = Field(default_factory=list)


class FitnessPlan(BaseModel):
    version: int = 1
    nutrition: NutritionPlan
    training: TrainingPlan
    changelog: list[str] = Field(default_factory=list)
