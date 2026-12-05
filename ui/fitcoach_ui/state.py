"""UI state. The session id lives in the browser's localStorage: reload the page or restart
the API and the plan and conversation come back from the LangGraph checkpointer in Redis.

Flow: intake survey → plan is built (streamed progress) → plan dashboard + chat to edit it.
"""

from __future__ import annotations

import dataclasses
import os
import uuid
from typing import Any

import reflex as rx

from fitcoach_ui import api_client

PHOENIX_URL = os.getenv("PHOENIX_UI_URL", "http://localhost:6006")

STEPS = ["About you", "Lifestyle", "Goal", "Food", "Health"]
ROUTE_LABELS = {
    "coach": "Coach · RAG",
    "nutrition": "Nutrition · calculator",
    "plan_editor": "Plan editor",
    "synthesizer": "Writer",
    "ask_profile": "Ask for data",
    "guardrail": "Safety check",
    "plan_nutrition": "Meal plan",
    "plan_training": "Training plan",
    "plan_finalize": "Assemble",
}
BUILD_STEPS = [
    ("profile", "Saving your profile"),
    ("plan_nutrition", "Calculating calories & designing your meals"),
    ("plan_training", "Designing your training split"),
    ("plan_finalize", "Assembling and safety-checking your plan"),
]
PROFILE_LABELS = {
    "sex": "Sex",
    "age": "Age",
    "height_cm": "Height (cm)",
    "weight_kg": "Weight (kg)",
    "body_fat_pct": "Body fat (%)",
    "activity": "Daily activity",
    "experience": "Experience",
    "days_per_week": "Training days",
    "equipment": "Equipment",
    "goal": "Goal",
    "diet": "Diet",
    "meals_per_day": "Meals per day",
    "favorite_foods": "Favourite foods",
    "disliked_foods": "Dislikes",
    "allergies": "Allergies",
    "medications": "Medications",
    "injuries": "Injuries",
}
DEFAULT_FORM = {
    "sex": "",
    "age": "",
    "height_cm": "",
    "weight_kg": "",
    "body_fat_pct": "",
    "activity": "",
    "experience": "",
    "days_per_week": "3",
    "equipment": "",
    "goal": "",
    "diet": "omnivore",
    "meals_per_day": "4",
    "injuries": "",
}
LIST_FIELDS = ["favorite_foods", "disliked_foods", "allergies", "medications"]
SURVEY_MESSAGE = "📝 Submitted my intake survey"
SUGGESTIONS = [
    "Swap a food I don't like",
    "I can only train 3 days now",
    "More protein at breakfast",
    "Why these exercises?",
]


@dataclasses.dataclass
class Meal:
    name: str = ""
    kcal: int = 0
    protein_g: int = 0
    foods: list[list[str]] = dataclasses.field(default_factory=list)  # [food, amount]
    recipe: str = ""  # cookbook recipe title, "" for a simple meal
    servings: str = ""  # e.g. "1.25x"
    macros: str = ""  # "C 50 g · F 10 g" for recipe meals
    steps: list[str] = dataclasses.field(default_factory=list)
    swaps: str = ""  # "greek yogurt 0% → lactose-free greek yogurt 0%; ..."


@dataclasses.dataclass
class Exercise:
    name: str = ""
    sets: int = 0
    reps: str = ""
    rest: str = ""
    notes: str = ""


@dataclasses.dataclass
class Day:
    title: str = ""
    focus: str = ""
    exercises: list[Exercise] = dataclasses.field(default_factory=list)


def new_session_id() -> str:
    return f"web-{uuid.uuid4().hex[:12]}"


def _number(value: str, low: float, high: float, label: str, required: bool = True) -> str:
    if not value.strip():
        return f"{label} is required." if required else ""
    try:
        number = float(value)
    except ValueError:
        return f"{label} must be a number."
    if not low <= number <= high:
        return f"{label} must be between {low:g} and {high:g}."
    return ""


class AppState(rx.State):
    session_id: str = rx.LocalStorage("", name="fitcoach_session")
    view: str = "loading"  # loading | survey | building | dashboard

    # ---- survey
    step: int = 0
    form: dict[str, str] = dict(DEFAULT_FORM)
    lists: dict[str, list[str]] = {name: [] for name in LIST_FIELDS}
    chip_drafts: dict[str, str] = {name: "" for name in LIST_FIELDS}
    form_error: str = ""

    # ---- plan building progress
    build_done: list[str] = []
    build_error: str = ""

    # ---- plan
    has_plan: bool = False
    plan_version: int = 0
    changelog: list[str] = []
    macros: dict[str, int] = {}
    formula: str = ""
    meals: list[Meal] = []
    tips: list[str] = []
    split: str = ""
    warmup: str = ""
    progression: str = ""
    days: list[Day] = []
    sources: list[str] = []
    profile_rows: list[list[str]] = []
    tab: str = "nutrition"

    # ---- chat
    messages: list[dict[str, str]] = []
    question: str = ""
    loading: bool = False
    chat_error: str = ""
    route: list[str] = []
    phoenix_url: str = PHOENIX_URL

    # ------------------------------------------------------------------ computed
    @rx.var
    def step_title(self) -> str:
        return STEPS[self.step]

    @rx.var
    def step_progress(self) -> int:
        return round((self.step + 1) * 100 / len(STEPS))

    @rx.var
    def is_last_step(self) -> bool:
        return self.step == len(STEPS) - 1

    @rx.var
    def macro_pct(self) -> dict[str, int]:
        kcal = self.macros.get("target_kcal") or 0
        if not kcal:
            return {"protein": 0, "carbs": 0, "fat": 0}
        return {
            "protein": round(self.macros["protein_g"] * 4 * 100 / kcal),
            "carbs": round(self.macros["carbs_g"] * 4 * 100 / kcal),
            "fat": round(self.macros["fat_g"] * 9 * 100 / kcal),
        }

    @rx.var
    def goal_label(self) -> str:
        return {
            "gain_muscle": "Build muscle",
            "lose_fat": "Lose fat",
            "recomp": "Body recomposition",
        }.get(self.form.get("goal", ""), "Your plan")

    @rx.var
    def adjustment_label(self) -> str:
        adj = self.macros.get("adjustment_kcal", 0)
        if adj > 0:
            return f"+{adj} kcal surplus"
        if adj < 0:
            return f"{adj} kcal deficit"
        return "maintenance"

    @rx.var
    def build_steps(self) -> list[list[str]]:
        """[label, status] with status done | active | pending."""
        done = set(self.build_done)
        parallel_done = {"plan_nutrition", "plan_training"} <= done
        rows = []
        for key, label in BUILD_STEPS:
            if key in done:
                status = "done"
            elif key in ("plan_nutrition", "plan_training"):  # these run in parallel
                status = "active"
            else:
                status = "active" if parallel_done else "pending"
            rows.append([label, status])
        return rows

    # ------------------------------------------------------------------ lifecycle
    @rx.event
    async def on_load(self) -> None:
        if not self.session_id:
            self.session_id = new_session_id()
        try:
            plan = await api_client.get_json(f"/v1/sessions/{self.session_id}/plan")
            history = await api_client.get_json(f"/v1/sessions/{self.session_id}/history")
        except Exception as exc:  # noqa: BLE001 - show it, never crash the page
            self.chat_error = f"API not reachable: {exc}"
            self.view = "survey"
            return
        self.messages = [
            {
                "role": m["role"],
                "content": SURVEY_MESSAGE
                if m["role"] == "user" and m["content"].startswith("Here is my intake survey")
                else m["content"],
            }
            for m in history["messages"]
        ]
        self._apply_profile(plan.get("profile") or {})
        if plan.get("plan"):
            self._apply_plan(plan["plan"])
            self.view = "dashboard"
        else:
            self.view = "dashboard" if self.messages else "survey"

    @rx.event
    def reset_session(self) -> Any:
        self.session_id = new_session_id()
        self.messages, self.route, self.chat_error = [], [], ""
        self.has_plan, self.plan_version, self.changelog = False, 0, []
        self.form, self.lists = dict(DEFAULT_FORM), {name: [] for name in LIST_FIELDS}
        self.profile_rows, self.step, self.form_error = [], 0, ""
        self.view = "survey"
        return rx.toast("Started a fresh session")

    @rx.event
    def retake_survey(self) -> None:
        self.step, self.form_error, self.view = 0, "", "survey"

    @rx.event
    def skip_survey(self) -> None:
        self.view = "dashboard"

    @rx.event
    def back_to_dashboard(self) -> None:
        self.view = "dashboard"

    @rx.event
    def set_tab(self, value: str) -> None:
        self.tab = value

    # ------------------------------------------------------------------ survey
    @rx.event
    def set_field(self, name: str, value: str) -> None:
        self.form = {**self.form, name: value}
        self.form_error = ""

    @rx.event
    def set_chip_draft(self, name: str, value: str) -> None:
        self.chip_drafts = {**self.chip_drafts, name: value}

    @rx.event
    def add_chip(self, name: str) -> None:
        parts = [p.strip().lower() for p in self.chip_drafts.get(name, "").split(",")]
        current = list(self.lists.get(name, []))
        for part in parts:
            if len(part) >= 2 and part not in current and len(current) < 15:
                current.append(part[:40])
        self.lists = {**self.lists, name: current}
        self.chip_drafts = {**self.chip_drafts, name: ""}

    @rx.event
    def chip_key(self, name: str, key: str) -> Any:
        if key == "Enter":
            return AppState.add_chip(name)
        return None

    @rx.event
    def remove_chip(self, name: str, value: str) -> None:
        self.lists = {**self.lists, name: [v for v in self.lists.get(name, []) if v != value]}

    def _step_error(self) -> str:
        f = self.form
        if self.step == 0:
            if not f["sex"]:
                return "Please choose your sex (used by the calorie formula)."
            for field, low, high, label, required in (
                ("age", 16, 90, "Age", True),
                ("height_cm", 121, 229, "Height", True),
                ("weight_kg", 31, 299, "Weight", True),
                ("body_fat_pct", 3, 60, "Body fat", False),
            ):
                if error := _number(f[field], low, high, label, required):
                    return error
        if self.step == 1:
            for field, label in (
                ("activity", "your daily activity"),
                ("experience", "your experience"),
                ("equipment", "where you train"),
            ):
                if not f[field]:
                    return f"Please choose {label}."
        if self.step == 2 and not f["goal"]:
            return "Please choose a goal."
        return ""

    @rx.event
    def next_step(self) -> Any:
        if error := self._step_error():
            self.form_error = error
            return None
        self.form_error = ""
        if self.step < len(STEPS) - 1:
            self.step += 1
            return None
        return AppState.build_plan

    @rx.event
    def prev_step(self) -> None:
        self.form_error = ""
        self.step = max(0, self.step - 1)

    def _intake(self) -> dict[str, Any]:
        f = self.form
        intake: dict[str, Any] = {
            "sex": f["sex"],
            "age": int(float(f["age"])),
            "height_cm": float(f["height_cm"]),
            "weight_kg": float(f["weight_kg"]),
            "body_fat_pct": float(f["body_fat_pct"]) if f["body_fat_pct"].strip() else None,
            "activity": f["activity"],
            "experience": f["experience"],
            "days_per_week": int(f["days_per_week"]),
            "equipment": f["equipment"],
            "goal": f["goal"],
            "diet": f["diet"],
            "meals_per_day": int(f["meals_per_day"]),
            "injuries": f["injuries"].strip() or None,
        }
        intake.update({name: list(self.lists.get(name, [])) for name in LIST_FIELDS})
        return intake

    @rx.event(background=True)
    async def build_plan(self) -> Any:
        async with self:
            intake = self._intake()
            session_id = self.session_id
            self.view = "building"
            self.build_done = ["profile"]
            self.build_error = ""
        try:
            async for event, data in api_client.stream_plan(session_id, intake):
                async with self:
                    if event == "route" and data.get("next"):
                        self.build_done = [*self.build_done, data["next"]]
                    elif event == "done":
                        self._apply_turn(data)
                        self.messages = [
                            *self.messages,
                            {"role": "user", "content": SURVEY_MESSAGE},
                            {"role": "assistant", "content": data["answer"]},
                        ]
                        self.tab = "nutrition"
                        self.view = "dashboard"
                    elif event == "error":
                        self.build_error = str(data.get("detail") or data.get("error"))
        except Exception as exc:  # noqa: BLE001
            async with self:
                self.build_error = f"Request failed: {exc}"
        async with self:
            if self.view == "dashboard":
                return rx.toast.success("Your plan is ready")
        return None

    # ------------------------------------------------------------------ chat
    @rx.event
    def set_question(self, value: str) -> None:
        self.question = value

    @rx.event
    def ask(self, text: str) -> Any:
        self.question = text
        return AppState.send

    @rx.event(background=True)
    async def send(self) -> Any:
        async with self:
            text = self.question.strip()
            if not text or self.loading:
                return None
            self.question = ""
            self.loading = True
            self.chat_error = ""
            self.route = []
            self.messages = [
                *self.messages,
                {"role": "user", "content": text},
                {"role": "assistant", "content": ""},
            ]
            session_id = self.session_id
            version_before = self.plan_version
        toast = None
        try:
            async for event, data in api_client.stream_chat(session_id, text):
                async with self:
                    if event == "route" and data.get("next") and not data.get("done"):
                        self.route = [*self.route, ROUTE_LABELS.get(data["next"], data["next"])]
                    elif event == "token":
                        last = self.messages[-1]
                        self.messages = [
                            *self.messages[:-1],
                            {"role": "assistant", "content": last["content"] + data["text"]},
                        ]
                    elif event == "done":
                        self.messages = [
                            *self.messages[:-1],
                            {"role": "assistant", "content": data["answer"]},
                        ]
                        self._apply_turn(data)
                        if self.plan_version > version_before:
                            toast = rx.toast.success(f"Plan updated to v{self.plan_version}")
                    elif event == "error":
                        self.chat_error = str(data.get("detail") or data.get("error"))
        except Exception as exc:  # noqa: BLE001
            async with self:
                self.chat_error = f"Request failed: {exc}"
        finally:
            async with self:
                self.loading = False
                # Drop the placeholder bubble if the turn failed before any text arrived.
                if self.messages and self.messages[-1] == {"role": "assistant", "content": ""}:
                    self.messages = self.messages[:-2]
                    self.question = text
        return toast

    # ------------------------------------------------------------------ mapping
    def _apply_turn(self, data: dict[str, Any]) -> None:
        self.route = [ROUTE_LABELS.get(r, r) for r in data.get("route", [])]
        self._apply_profile(data.get("profile") or {})
        if data.get("plan"):
            self._apply_plan(data["plan"])

    def _apply_profile(self, profile: dict[str, Any]) -> None:
        rows = []
        for key, label in PROFILE_LABELS.items():
            value = profile.get(key)
            if value in (None, "", []):
                continue
            text = ", ".join(value) if isinstance(value, list) else str(value)
            rows.append([label, text.replace("_", " ")])
        self.profile_rows = rows
        # Pre-fill the survey so "Retake survey" starts from what we know.
        form = dict(DEFAULT_FORM)
        for key in DEFAULT_FORM:
            if profile.get(key) not in (None, ""):
                value = profile[key]
                form[key] = str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
        if profile.get("goal") not in ("gain_muscle", "lose_fat", "recomp"):
            form["goal"] = ""
        self.form = form
        self.lists = {name: list(profile.get(name) or []) for name in LIST_FIELDS}

    def _apply_plan(self, plan: dict[str, Any]) -> None:
        nutrition, training = plan["nutrition"], plan["training"]
        m = nutrition["macros"]
        self.has_plan = True
        self.plan_version = plan["version"]
        self.changelog = list(reversed(plan.get("changelog", [])))
        self.macros = {
            k: int(m[k])
            for k in ("bmr", "tdee", "adjustment_kcal", "target_kcal", "protein_g", "fat_g", "carbs_g")
        }
        self.formula = "Katch-McArdle" if m.get("formula") == "katch_mcardle" else "Mifflin-St Jeor"
        self.meals = [
            Meal(
                name=meal["name"],
                kcal=meal["kcal"],
                protein_g=meal["protein_g"],
                foods=[[i["food"], i["amount"]] for i in meal["items"]],
                recipe=(meal.get("recipe") or {}).get("title", ""),
                servings=f"{(meal.get('recipe') or {}).get('servings', 1):g}x",
                macros=(
                    f"C {meal['recipe']['carbs_g']} g · F {meal['recipe']['fat_g']} g"
                    if meal.get("recipe")
                    else ""
                ),
                steps=list((meal.get("recipe") or {}).get("steps", [])),
                swaps="; ".join((meal.get("recipe") or {}).get("swaps", [])),
            )
            for meal in nutrition["meals"]
        ]
        self.tips = list(nutrition.get("tips", []))
        self.split = training["split"]
        self.warmup = training.get("warmup", "")
        self.progression = training.get("progression", "")
        self.days = [
            Day(
                title=d["title"],
                focus=d["focus"],
                exercises=[
                    Exercise(
                        name=e["name"],
                        sets=e["sets"],
                        reps=e["reps"],
                        rest=f"{e['rest_s'] // 60}:{e['rest_s'] % 60:02d}",
                        notes=e.get("notes", ""),
                    )
                    for e in d["exercises"]
                ],
            )
            for d in training["days"]
        ]
        files = [s["file"] for s in [*training.get("sources", []), *nutrition.get("sources", [])]]
        self.sources = list(dict.fromkeys(files))
