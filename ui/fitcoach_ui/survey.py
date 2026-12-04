"""The intake survey (5 short steps) and the plan-building progress screen."""

from __future__ import annotations

import reflex as rx

from fitcoach_ui.common import icon_box
from fitcoach_ui.state import STEPS, AppState

Option = tuple[str, str, str, str]  # value, label, description, icon


def field(label: str, control: rx.Component, hint: str = "") -> rx.Component:
    return rx.vstack(
        rx.text(label, size="2", weight="medium"),
        control,
        rx.cond(hint != "", rx.text(hint, size="1", color_scheme="gray")),
        spacing="1",
        width="100%",
    )


def number(name: str, placeholder: str, unit: str) -> rx.Component:
    return rx.input(
        rx.input.slot(rx.text(unit, size="2", color_scheme="gray"), side="right"),
        value=AppState.form[name],
        on_change=lambda v: AppState.set_field(name, v),
        type="number",
        placeholder=placeholder,
        size="3",
        width="100%",
    )


def choice_cards(name: str, options: list[Option], columns: str = "3") -> rx.Component:
    return rx.radio_cards.root(
        *[
            rx.radio_cards.item(
                rx.hstack(
                    rx.icon(icon, size=20, color=rx.color("accent", 10)),
                    rx.vstack(
                        rx.text(label, size="2", weight="bold"),
                        rx.cond(desc != "", rx.text(desc, size="1", color_scheme="gray")),
                        spacing="0",
                        align="start",
                    ),
                    align="center",
                    spacing="3",
                    width="100%",
                ),
                value=value,
                padding="0.9em",
            )
            for value, label, desc, icon in options
        ],
        value=AppState.form[name],
        on_value_change=lambda v: AppState.set_field(name, v),
        columns=rx.breakpoints(initial="1", sm=columns),
        size="1",
        gap="0.5rem",
        width="100%",
    )


def segmented(name: str, options: list[tuple[str, str]]) -> rx.Component:
    return rx.segmented_control.root(
        *[rx.segmented_control.item(label, value=value) for value, label in options],
        value=AppState.form[name],
        on_change=lambda v: AppState.set_field(name, v),
        size="2",
        width="100%",
    )


def chips(name: str, placeholder: str, color: str) -> rx.Component:
    return rx.vstack(
        rx.hstack(
            rx.input(
                value=AppState.chip_drafts[name],
                on_change=lambda v: AppState.set_chip_draft(name, v),
                on_key_down=lambda key: AppState.chip_key(name, key),
                placeholder=placeholder,
                size="3",
                flex="1",
            ),
            rx.button(
                rx.icon("plus", size=16), "Add", variant="soft", size="3",
                on_click=AppState.add_chip(name),
            ),
            width="100%",
        ),
        rx.flex(
            rx.foreach(
                AppState.lists[name],
                lambda value: rx.badge(
                    value,
                    rx.icon(
                        "x", size=12, cursor="pointer",
                        on_click=AppState.remove_chip(name, value),
                    ),
                    color_scheme=color,
                    variant="soft",
                    radius="full",
                    size="2",
                ),
            ),
            wrap="wrap",
            gap="0.5rem",
        ),
        width="100%",
        spacing="2",
    )


# ---------------------------------------------------------------------------- steps
def step_about() -> rx.Component:
    return rx.vstack(
        field(
            "Sex",
            choice_cards(
                "sex",
                [
                    ("female", "Female", "", "venus"),
                    ("male", "Male", "", "mars-stroke"),
                ],
                columns="2",
            ),
            "Used by the calorie formula.",
        ),
        rx.grid(
            field("Age", number("age", "28", "years")),
            field("Height", number("height_cm", "175", "cm")),
            field("Weight", number("weight_kg", "78", "kg")),
            columns=rx.breakpoints(initial="1", sm="3"),
            gap="0.75rem",
            width="100%",
        ),
        field(
            "Body fat (optional)",
            number("body_fat_pct", "e.g. 18", "%"),
            "If you know it (smart scale, DEXA), we use the more precise Katch-McArdle formula.",
        ),
        spacing="5",
        width="100%",
    )


def step_lifestyle() -> rx.Component:
    return rx.vstack(
        field(
            "Daily activity outside your workouts",
            choice_cards(
                "activity",
                [
                    ("sedentary", "Sedentary", "Desk job, little walking", "armchair"),
                    ("light", "Lightly active", "Some walking every day", "footprints"),
                    ("moderate", "Moderately active", "On your feet a lot", "bike"),
                    ("active", "Very active", "Physical job or sport", "zap"),
                ],
                columns="2",
            ),
        ),
        field(
            "Training experience",
            choice_cards(
                "experience",
                [
                    ("beginner", "Beginner", "< 1 year", "sprout"),
                    ("intermediate", "Intermediate", "1-3 years", "trending-up"),
                    ("advanced", "Advanced", "3+ years", "trophy"),
                ],
            ),
        ),
        field(
            "Where do you train?",
            choice_cards(
                "equipment",
                [
                    ("gym", "Gym", "Full equipment", "building-2"),
                    ("home_dumbbells", "Home", "Dumbbells + bench", "house"),
                    ("bodyweight", "Bodyweight", "No equipment", "person-standing"),
                ],
            ),
        ),
        field(
            "Days per week you want to train",
            segmented("days_per_week", [(str(d), f"{d} days") for d in range(2, 7)]),
        ),
        spacing="5",
        width="100%",
    )


def goal_card(value: str, title: str, desc: str, icon: str) -> rx.Component:
    return rx.radio_cards.item(
        rx.vstack(
            icon_box(icon, size=22, box="44px"),
            rx.text(title, size="4", weight="bold"),
            rx.text(desc, size="2", color_scheme="gray"),
            spacing="2",
            align="start",
            width="100%",
        ),
        value=value,
        padding="1.2em",
        align_items="start",
        justify_content="start",
    )


def step_goal() -> rx.Component:
    return rx.radio_cards.root(
        goal_card("gain_muscle", "Build muscle", "A small calorie surplus and progressive "
                  "training to add size and strength.", "dumbbell"),
        goal_card("lose_fat", "Lose fat", "A moderate deficit with high protein to keep "
                  "your muscle while the fat comes off.", "flame"),
        goal_card("recomp", "Body recomposition", "Lose fat and build muscle at the same "
                  "time, eating close to maintenance.", "refresh-cw"),
        value=AppState.form["goal"],
        on_value_change=lambda v: AppState.set_field("goal", v),
        columns=rx.breakpoints(initial="1", sm="3"),
        gap="0.75rem",
        width="100%",
    )


def step_food() -> rx.Component:
    return rx.vstack(
        field(
            "Diet",
            segmented(
                "diet",
                [
                    ("omnivore", "Everything"),
                    ("pescatarian", "Pescatarian"),
                    ("vegetarian", "Vegetarian"),
                    ("vegan", "Vegan"),
                ],
            ),
        ),
        field(
            "Meals per day",
            segmented("meals_per_day", [(str(n), str(n)) for n in range(2, 7)]),
        ),
        field(
            "Favourite foods",
            chips("favorite_foods", "e.g. salmon, rice, bananas — press Enter", "grass"),
            "We build your meals around them when they fit your targets.",
        ),
        field(
            "Foods you don't like",
            chips("disliked_foods", "e.g. broccoli", "gray"),
        ),
        field(
            "Allergies or intolerances",
            chips("allergies", "e.g. peanuts, lactose, gluten", "red"),
            "Every food in your plan is checked against these by code, not only by the AI.",
        ),
        spacing="5",
        width="100%",
    )


def step_health() -> rx.Component:
    return rx.vstack(
        field(
            "Medications (optional)",
            chips("medications", "e.g. levothyroxine", "violet"),
            "Some medicines affect appetite or exercise tolerance. We'll remind you to check "
            "the plan with your doctor.",
        ),
        field(
            "Injuries or limitations (optional)",
            rx.text_area(
                value=AppState.form["injuries"],
                on_change=lambda v: AppState.set_field("injuries", v),
                placeholder="e.g. left shoulder impingement, avoid overhead pressing",
                size="3",
                rows="3",
                width="100%",
            ),
            "The coach avoids exercises that load them.",
        ),
        rx.callout(
            "FitCoach gives general fitness information, not medical advice.",
            icon="info",
            color_scheme="gray",
            size="1",
            width="100%",
        ),
        spacing="5",
        width="100%",
    )


# ---------------------------------------------------------------------------- layout
def stepper() -> rx.Component:
    items = []
    for i, label in enumerate(STEPS):
        reached = AppState.step >= i
        items.append(
            rx.vstack(
                rx.box(
                    height="4px",
                    width="100%",
                    border_radius="4px",
                    background=rx.cond(reached, rx.color("accent", 9), rx.color("gray", 5)),
                    transition="background 0.3s",
                ),
                rx.text(
                    label,
                    size="1",
                    weight=rx.cond(AppState.step == i, "bold", "regular"),
                    color=rx.cond(reached, rx.color("accent", 11), rx.color("gray", 9)),
                ),
                spacing="2",
                flex="1",
                align="start",
            )
        )
    return rx.hstack(*items, width="100%", spacing="2")


def survey() -> rx.Component:
    return rx.box(
        rx.vstack(
            rx.vstack(
                rx.badge(
                    rx.icon("timer", size=12), "2 minutes · 5 steps",
                    radius="full", variant="surface",
                ),
                rx.heading(
                    "Let's build your plan", size="8", weight="bold", letter_spacing="-0.03em"
                ),
                rx.text(
                    "Tell us about you and FitCoach designs your nutrition and training plan. "
                    "Afterwards, change anything just by chatting.",
                    color_scheme="gray",
                    size="3",
                    text_align="center",
                    max_width="520px",
                ),
                align="center",
                spacing="3",
            ),
            stepper(),
            rx.card(
                rx.vstack(
                    rx.hstack(
                        rx.text("Step ", AppState.step + 1, " of 5", size="2", color_scheme="gray"),
                        rx.spacer(),
                    ),
                    rx.heading(AppState.step_title, size="6", margin_top="-0.4em"),
                    rx.match(
                        AppState.step,
                        (0, step_about()),
                        (1, step_lifestyle()),
                        (2, step_goal()),
                        (3, step_food()),
                        step_health(),
                    ),
                    rx.cond(
                        AppState.form_error != "",
                        rx.callout(
                            AppState.form_error,
                            icon="triangle-alert",
                            color_scheme="red",
                            size="1",
                            width="100%",
                        ),
                    ),
                    rx.hstack(
                        rx.button(
                            rx.icon("chevron-left", size=16),
                            "Back",
                            variant="soft",
                            color_scheme="gray",
                            size="3",
                            on_click=AppState.prev_step,
                            disabled=AppState.step == 0,
                        ),
                        rx.spacer(),
                        rx.button(
                            rx.cond(AppState.is_last_step, "Build my plan", "Continue"),
                            rx.cond(
                                AppState.is_last_step,
                                rx.icon("sparkles", size=16),
                                rx.icon("chevron-right", size=16),
                            ),
                            size="3",
                            on_click=AppState.next_step,
                        ),
                        width="100%",
                        padding_top="0.5em",
                    ),
                    spacing="4",
                    width="100%",
                ),
                size="4",
                width="100%",
            ),
            rx.button(
                "Skip the survey and just chat",
                variant="ghost",
                color_scheme="gray",
                size="2",
                on_click=AppState.skip_survey,
            ),
            max_width="760px",
            width="100%",
            margin="0 auto",
            spacing="5",
            align="center",
            padding="2.5em 1.25em 4em",
        ),
        width="100%",
        flex="1",
        overflow_y="auto",
        background=(
            f"radial-gradient(ellipse 80% 50% at 50% -10%, {rx.color('accent', 4)}, transparent)"
        ),
    )


def build_row(row: rx.Var[list[str]]) -> rx.Component:
    status = row[1]
    return rx.hstack(
        rx.match(
            status,
            ("done", rx.icon("circle-check", size=22, color=rx.color("grass", 10))),
            ("active", rx.spinner(size="3")),
            rx.icon("circle-dashed", size=22, color=rx.color("gray", 8)),
        ),
        rx.text(
            row[0],
            size="3",
            weight=rx.cond(status == "active", "bold", "regular"),
            color=rx.cond(status == "pending", rx.color("gray", 9), rx.color("gray", 12)),
        ),
        align="center",
        spacing="3",
        width="100%",
    )


def building() -> rx.Component:
    return rx.center(
        rx.card(
            rx.vstack(
                icon_box("sparkles", size=26, box="56px"),
                rx.heading("Building your plan", size="6"),
                rx.text(
                    "A nutritionist agent and a coach agent are working in parallel. "
                    "Every number comes from a calculator and every food is checked "
                    "against your allergies.",
                    color_scheme="gray",
                    size="2",
                    text_align="center",
                ),
                rx.vstack(
                    rx.foreach(AppState.build_steps, build_row),
                    spacing="3",
                    width="100%",
                    padding_y="0.75em",
                ),
                rx.cond(
                    AppState.build_error != "",
                    rx.vstack(
                        rx.callout(
                            AppState.build_error,
                            icon="triangle-alert",
                            color_scheme="red",
                            width="100%",
                        ),
                        rx.hstack(
                            rx.button(
                                "Back to survey", variant="soft", color_scheme="gray",
                                on_click=AppState.retake_survey,
                            ),
                            rx.button(
                                rx.icon("rotate-cw", size=16), "Try again",
                                on_click=AppState.build_plan,
                            ),
                        ),
                        width="100%",
                        align="center",
                    ),
                ),
                spacing="3",
                align="center",
                width="100%",
            ),
            size="4",
            width="100%",
            max_width="480px",
        ),
        flex="1",
        width="100%",
        padding="2em",
        background=(
            f"radial-gradient(ellipse 80% 50% at 50% -10%, {rx.color('accent', 4)}, transparent)"
        ),
    )
