"""Deterministic plan checks. No LLM: rules a plan must satisfy, applied to every draft.

The generators send the problems back to the model for one more attempt. Anything still
wrong after the last attempt is repaired here (items and exercises are removed), so a
plan with an allergen or the wrong equipment never reaches the user.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from fitcoach.domain import FoodItem, TrainingDay, UserProfile

MEAT = [
    "chicken", "beef", "pork", "turkey", "lamb", "ham", "bacon", "steak", "sausage", "veal",
    "duck", "jerky", "salami", "prosciutto", "chorizo", "mince", "meatball",
]  # fmt: skip
FISH = [
    "fish", "salmon", "tuna", "cod", "tilapia", "sardine", "mackerel", "trout", "anchov",
    "hake", "sea bass", "haddock",
]  # fmt: skip
SHELLFISH = ["shrimp", "prawn", "crab", "lobster", "mussel", "clam", "oyster", "scallop", "squid"]
DAIRY = [
    "milk", "cheese", "yogurt", "yoghurt", "whey", "butter", "cream", "kefir", "casein", "skyr",
    "quark", "ghee", "cottage", "mozzarella", "parmesan", "feta", "ricotta",
]  # fmt: skip
PLANT_DAIRY = [
    "peanut butter", "almond butter", "nut butter", "cashew butter", "cocoa butter",
    "oat milk", "almond milk", "soy milk", "coconut milk", "rice milk", "pea milk",
    "coconut yogurt", "soy yogurt", "vegan cheese", "plant-based", "plant protein",
    "coconut cream",
]  # fmt: skip
EGG = ["egg", "mayonnaise", "mayo", "meringue"]
GLUTEN = [
    "wheat", "bread", "pasta", "couscous", "barley", "rye", "seitan", "bagel", "tortilla",
    "noodle", "cracker", "flour", "spelt", "bulgur", "pita", "wrap", "cereal", "granola",
]  # fmt: skip
GLUTEN_FREE = [
    "gluten-free", "gluten free", "rice noodle", "corn tortilla", "rice cracker", "coconut flour",
]  # fmt: skip
TREE_NUTS = [
    "almond", "walnut", "cashew", "pistachio", "hazelnut", "pecan", "macadamia", "brazil nut",
    "mixed nuts", "nut butter",
]  # fmt: skip
SOY = ["soy", "tofu", "tempeh", "edamame", "miso"]

ALLERGY_GROUPS: dict[str, tuple[list[str], list[str]]] = {
    # allergy keyword → (forbidden terms, allowed phrases that contain a forbidden term)
    "peanut": (["peanut"], []),
    "nut": (TREE_NUTS + ["peanut"], ["coconut", "nutmeg"]),
    "dairy": (DAIRY, PLANT_DAIRY),
    "lactose": (DAIRY, PLANT_DAIRY + ["lactose-free", "lactose free"]),
    "milk": (DAIRY, PLANT_DAIRY),
    "gluten": (GLUTEN, GLUTEN_FREE),
    "wheat": (GLUTEN, GLUTEN_FREE),
    "celiac": (GLUTEN, GLUTEN_FREE),
    "coeliac": (GLUTEN, GLUTEN_FREE),
    "egg": (EGG, ["eggplant", "vegan mayo"]),
    "soy": (SOY, []),
    "shellfish": (SHELLFISH, []),
    "seafood": (SHELLFISH + FISH, []),
    "fish": (FISH, []),
    "sesame": (["sesame", "tahini"], []),
}
# A qualifier that makes the whole item safe for that rule ("lactose-free yogurt" is fine
# for a lactose intolerance; it is still dairy, so it is NOT exempt for a milk allergy).
DAIRY_FREE = ["dairy-free", "dairy free", "plant-based", "vegan"]
ALLERGY_EXEMPT: dict[str, list[str]] = {
    "lactose": ["lactose-free", "lactose free", *DAIRY_FREE],
    "dairy": DAIRY_FREE,
    "milk": DAIRY_FREE,
    "gluten": ["gluten-free", "gluten free"],
    "wheat": ["gluten-free", "gluten free", "wheat-free"],
    "celiac": ["gluten-free", "gluten free"],
    "coeliac": ["gluten-free", "gluten free"],
    "egg": ["egg-free", "vegan"],
    "nut": ["nut-free"],
    "peanut": ["peanut-free"],
}
DIET_EXEMPT: dict[str, list[str]] = {
    "vegan": ["vegan", "plant-based", *DAIRY_FREE],
    "vegetarian": ["vegetarian", "vegan", "plant-based", "meatless", "meat-free"],
    "pescatarian": ["vegetarian", "vegan", "plant-based", "meatless", "meat-free"],
}
DIET_RULES: dict[str, tuple[list[str], list[str]]] = {
    "vegetarian": (MEAT + FISH + SHELLFISH + ["gelatin"], []),
    "pescatarian": (MEAT, []),
    "vegan": (
        MEAT + FISH + SHELLFISH + DAIRY + EGG + ["honey", "gelatin"],
        PLANT_DAIRY + ["eggplant", "vegan mayo"],
    ),
}
EQUIPMENT_RULES: dict[str, list[str]] = {
    "bodyweight": [
        "barbell", "dumbbell", "kettlebell", "machine", "cable", "smith", "leg press",
        "pulldown", "ez bar", "ez-bar", "trap bar", "hack squat", "pec deck",
    ],
    "home_dumbbells": [
        "barbell", "machine", "cable", "smith", "leg press", "pulldown", "ez bar", "ez-bar",
        "trap bar", "hack squat", "pec deck",
    ],
}  # fmt: skip


@dataclass
class Rule:
    """A reason (shown to the user and the model) and the terms it forbids."""

    reason: str
    terms: list[str]
    allowed: list[str] = field(default_factory=list)
    exempt: list[str] = field(default_factory=list)

    def violates(self, text: str) -> str | None:
        lowered = text.lower()
        if any(qualifier in lowered for qualifier in self.exempt):
            return None
        for phrase in self.allowed:
            lowered = lowered.replace(phrase, " ")
        for term in self.terms:
            if re.search(rf"\b{re.escape(term)}(?:e?s)?\b", lowered):
                return term
        return None


def _singular(word: str) -> str:
    word = word.lower().strip()
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("oes") or word.endswith("ches"):
        return word[:-2]
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


def food_rules(profile: UserProfile) -> list[Rule]:
    rules: list[Rule] = []
    for allergy in profile.allergies:
        key = next((k for k in ALLERGY_GROUPS if re.search(rf"\b{k}s?\b", allergy.lower())), None)
        if key:
            terms, allowed = ALLERGY_GROUPS[key]
            rules.append(
                Rule(
                    f"allergy: {allergy}",
                    [*terms, _singular(allergy)],
                    allowed,
                    ALLERGY_EXEMPT.get(key, []),
                )
            )
        else:
            rules.append(Rule(f"allergy: {allergy}", [_singular(allergy)]))
    if profile.diet in DIET_RULES:
        terms, allowed = DIET_RULES[profile.diet]
        rules.append(
            Rule(f"{profile.diet} diet", terms, allowed, DIET_EXEMPT.get(profile.diet, []))
        )
    rules.extend(Rule(f"disliked: {food}", [_singular(food)]) for food in profile.disliked_foods)
    return rules


def item_violation(item: FoodItem, rules: list[Rule]) -> str | None:
    for rule in rules:
        term = rule.violates(item.food)
        if term:
            return f"'{item.food}' ({rule.reason})"
    return None


def meal_issues(meals: list[list[FoodItem]], expected_meals: int, rules: list[Rule]) -> list[str]:
    issues: list[str] = []
    if len(meals) != expected_meals:
        issues.append(f"The plan must have exactly {expected_meals} meals, not {len(meals)}.")
    for index, items in enumerate(meals, start=1):
        if not items:
            issues.append(f"Meal {index} has no foods.")
        for item in items:
            if violation := item_violation(item, rules):
                issues.append(f"Meal {index} contains a forbidden food: {violation}.")
    return issues


def scrub_items(items: list[FoodItem], rules: list[Rule]) -> tuple[list[FoodItem], list[str]]:
    kept, removed = [], []
    for item in items:
        violation = item_violation(item, rules)
        if violation:
            removed.append(violation)
        else:
            kept.append(item)
    return kept, removed


def equipment_violation(exercise_name: str, profile: UserProfile) -> str | None:
    for term in EQUIPMENT_RULES.get(profile.equipment or "gym", []):
        if re.search(rf"\b{re.escape(term)}s?\b", exercise_name.lower()):
            return term
    return None


def training_issues(days: list[TrainingDay], profile: UserProfile) -> list[str]:
    issues: list[str] = []
    expected = profile.days_per_week
    if expected and len(days) != expected:
        issues.append(f"The plan must have exactly {expected} training days, not {len(days)}.")
    for day in days:
        if not 3 <= len(day.exercises) <= 8:
            issues.append(f"'{day.title}' needs 3-8 exercises, has {len(day.exercises)}.")
        for ex in day.exercises:
            if term := equipment_violation(ex.name, profile):
                issues.append(
                    f"'{ex.name}' needs a {term}, but the user trains with: {profile.equipment}."
                )
            if not 1 <= ex.sets <= 6:
                issues.append(f"'{ex.name}': sets must be 1-6, got {ex.sets}.")
            if not 30 <= ex.rest_s <= 300:
                issues.append(f"'{ex.name}': rest must be 30-300 s, got {ex.rest_s}.")
    return issues


def scrub_training(
    days: list[TrainingDay], profile: UserProfile
) -> tuple[list[TrainingDay], list[str]]:
    removed: list[str] = []
    clean: list[TrainingDay] = []
    limit = profile.days_per_week or len(days)
    for day in days[:limit]:
        exercises = []
        for ex in day.exercises[:8]:
            if equipment_violation(ex.name, profile):
                removed.append(ex.name)
                continue
            exercises.append(
                ex.model_copy(
                    update={"sets": min(max(ex.sets, 1), 6), "rest_s": min(max(ex.rest_s, 30), 300)}
                )
            )
        clean.append(day.model_copy(update={"exercises": exercises}))
    return clean, removed
