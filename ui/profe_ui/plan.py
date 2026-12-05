"""The plan dashboard: macro overview, meals, training days, profile and history."""

from __future__ import annotations

import reflex as rx

from profe_ui.common import icon_box, section_label
from profe_ui.state import AppState, Day, Exercise, Meal


def macro_card(label: str, key: str, pct_key: str, icon: str, color: str) -> rx.Component:
    return rx.card(
        rx.vstack(
            rx.hstack(
                icon_box(icon, color=color, size=16, box="30px"),
                rx.text(label, size="2", color_scheme="gray", weight="medium"),
                align="center",
            ),
            rx.hstack(
                rx.text(AppState.macros[key], size="7", weight="bold"),
                rx.text("g", size="3", color_scheme="gray"),
                align="baseline",
                spacing="1",
            ),
            rx.progress(value=AppState.macro_pct[pct_key], color_scheme=color, size="2"),
            rx.text(AppState.macro_pct[pct_key], "% of calories", size="1", color_scheme="gray"),
            spacing="2",
            width="100%",
        ),
        size="2",
    )


def macro_overview() -> rx.Component:
    calories = rx.card(
        rx.vstack(
            rx.hstack(
                rx.center(
                    rx.icon("flame", size=16, color="white"),
                    width="30px",
                    height="30px",
                    border_radius="8px",
                    background="rgba(255,255,255,0.18)",
                ),
                rx.text("Daily target", size="2", weight="medium", color="rgba(255,255,255,0.85)"),
                align="center",
            ),
            rx.hstack(
                rx.text(AppState.macros["target_kcal"], size="8", weight="bold", color="white"),
                rx.text("kcal", size="3", color="rgba(255,255,255,0.8)"),
                align="baseline",
                spacing="1",
            ),
            rx.text(
                "Maintenance ", AppState.macros["tdee"], " · ", AppState.adjustment_label,
                size="1", color="rgba(255,255,255,0.85)",
            ),
            spacing="2",
            width="100%",
        ),
        size="2",
        background=f"linear-gradient(135deg, {rx.color('accent', 9)}, {rx.color('accent', 11)})",
        border="none",
    )
    return rx.grid(
        calories,
        macro_card("Protein", "protein_g", "protein", "beef", "tomato"),
        macro_card("Carbs", "carbs_g", "carbs", "wheat", "amber"),
        macro_card("Fat", "fat_g", "fat", "droplet", "cyan"),
        columns=rx.breakpoints(initial="2", lg="4"),
        gap="0.75rem",
        width="100%",
    )


# ---------------------------------------------------------------------------- nutrition
def food_row(item: rx.Var[list[str]]) -> rx.Component:
    return rx.hstack(
        rx.box(
            width="6px", height="6px", border_radius="50%",
            background=rx.color("accent", 9), flex_shrink="0",
        ),
        rx.text(
            item[0], size="2", weight="medium", flex="1",
            style={"text_transform": "capitalize"},
        ),
        rx.text(item[1], size="2", color_scheme="gray", text_align="right", white_space="nowrap"),
        align="center",
        width="100%",
        spacing="2",
    )


def recipe_steps(meal: rx.Var[Meal]) -> rx.Component:
    return rx.accordion.root(
        rx.accordion.item(
            header=rx.hstack(
                rx.icon("chef-hat", size=14), rx.text("How to make it", size="2"),
                align="center", spacing="2",
            ),
            content=rx.vstack(
                rx.foreach(
                    meal.steps,
                    lambda step, i: rx.hstack(
                        rx.text(i + 1, ".", size="2", weight="bold",
                                color=rx.color("accent", 11), min_width="1.2em"),
                        rx.text(step, size="2", color=rx.color("gray", 12)),
                        align="start",
                        spacing="1",
                    ),
                ),
                spacing="2",
                width="100%",
            ),
            value="steps",
        ),
        collapsible=True,
        type="single",
        variant="ghost",
        width="100%",
    )


def meal_card(meal: rx.Var[Meal]) -> rx.Component:
    is_recipe = meal.recipe != ""
    return rx.card(
        rx.vstack(
            rx.hstack(
                rx.cond(
                    is_recipe,
                    icon_box("chef-hat", size=16, box="34px"),
                    icon_box("utensils", size=16, box="34px"),
                ),
                rx.vstack(
                    rx.text(meal.name, size="3", weight="bold"),
                    rx.text(
                        rx.cond(is_recipe, "", "~"), meal.kcal, " kcal · ",
                        meal.protein_g, " g protein",
                        rx.cond(is_recipe, rx.text.span(" · ", meal.macros), ""),
                        size="1", color_scheme="gray",
                    ),
                    spacing="0",
                ),
                align="center",
            ),
            rx.cond(
                is_recipe,
                rx.vstack(
                    rx.hstack(
                        rx.badge(rx.icon("book-open", size=12), "Profe recipe",
                                 variant="soft", radius="full"),
                        rx.spacer(),
                        rx.tooltip(
                            rx.badge(meal.servings, " portion", variant="outline",
                                     color_scheme="gray"),
                            content="Recipe portion scaled to this meal's calories",
                        ),
                        align="center",
                        width="100%",
                    ),
                    rx.text(meal.recipe, size="3", weight="medium"),
                    rx.cond(
                        meal.swaps != "",
                        rx.callout(
                            rx.text(rx.text.strong("Adapted for you: "), meal.swaps),
                            icon="shield-check",
                            size="1",
                            color_scheme="amber",
                            variant="surface",
                            width="100%",
                        ),
                    ),
                    spacing="2",
                    width="100%",
                ),
            ),
            rx.separator(size="4"),
            rx.vstack(rx.foreach(meal.foods, food_row), spacing="2", width="100%"),
            rx.cond(is_recipe, recipe_steps(meal)),
            spacing="3",
            width="100%",
        ),
        size="2",
    )


def nutrition_tab() -> rx.Component:
    return rx.vstack(
        rx.grid(
            rx.foreach(AppState.meals, meal_card),
            columns=rx.breakpoints(initial="1", md="2"),
            gap="0.75rem",
            width="100%",
        ),
        rx.cond(
            AppState.tips.length() > 0,
            rx.card(
                rx.hstack(
                    icon_box("lightbulb", color="amber", size=16, box="34px"),
                    rx.vstack(
                        rx.text("Tips", weight="bold", size="3"),
                        rx.foreach(AppState.tips, lambda t: rx.text("• ", t, size="2")),
                        spacing="1",
                    ),
                    align="start",
                    spacing="3",
                ),
                size="2",
                width="100%",
                variant="surface",
            ),
        ),
        rx.text(
            "Calories: ", AppState.formula, " formula (BMR ", AppState.macros["bmr"],
            " kcal). Meals share the day evenly unless you ask for a bigger one; recipe "
            "portions are scaled to each "
            "meal's calories and their macros computed from the ingredients.",
            size="1",
            color_scheme="gray",
        ),
        spacing="4",
        width="100%",
    )


# ---------------------------------------------------------------------------- training
def exercise_row(ex: rx.Var[Exercise]) -> rx.Component:
    return rx.table.row(
        rx.table.cell(
            rx.vstack(
                rx.text(ex.name, size="2", weight="medium"),
                rx.cond(ex.notes != "", rx.text(ex.notes, size="1", color_scheme="gray")),
                spacing="0",
            )
        ),
        rx.table.cell(rx.text(ex.sets, " × ", ex.reps, size="2"), white_space="nowrap"),
        rx.table.cell(rx.text(ex.rest, size="2", color_scheme="gray"), white_space="nowrap"),
    )


def day_card(day: rx.Var[Day], index: rx.Var[int]) -> rx.Component:
    return rx.card(
        rx.vstack(
            rx.hstack(
                rx.center(
                    rx.text(index + 1, weight="bold", size="3"),
                    width="34px",
                    height="34px",
                    min_width="34px",
                    border_radius="10px",
                    background=rx.color("accent", 3),
                    color=rx.color("accent", 11),
                ),
                rx.vstack(
                    rx.text(day.title, size="3", weight="bold"),
                    rx.text(day.focus, size="1", color_scheme="gray"),
                    spacing="0",
                ),
                align="center",
            ),
            rx.table.root(
                rx.table.header(
                    rx.table.row(
                        rx.table.column_header_cell("Exercise"),
                        rx.table.column_header_cell("Sets × reps"),
                        rx.table.column_header_cell("Rest"),
                    )
                ),
                rx.table.body(rx.foreach(day.exercises, exercise_row)),
                size="1",
                variant="ghost",
                width="100%",
            ),
            spacing="3",
            width="100%",
        ),
        size="2",
    )


def note_card(icon: str, color: str, title: str, text: rx.Var[str]) -> rx.Component:
    return rx.card(
        rx.hstack(
            icon_box(icon, color=color, size=16, box="34px"),
            rx.vstack(
                rx.text(title, weight="bold", size="2"),
                rx.text(text, size="2", color_scheme="gray"),
                spacing="1",
            ),
            align="start",
            spacing="3",
        ),
        size="2",
        variant="surface",
    )


def training_tab() -> rx.Component:
    return rx.vstack(
        rx.grid(
            note_card("flame", "orange", "Warm-up", AppState.warmup),
            note_card("trending-up", "grass", "Progression", AppState.progression),
            columns=rx.breakpoints(initial="1", md="2"),
            gap="0.75rem",
            width="100%",
        ),
        rx.grid(
            rx.foreach(AppState.days, day_card),
            columns=rx.breakpoints(initial="1", xl="2"),
            gap="0.75rem",
            width="100%",
        ),
        spacing="4",
        width="100%",
    )


# ---------------------------------------------------------------------------- profile
def profile_tab() -> rx.Component:
    return rx.grid(
        rx.card(
            rx.vstack(
                rx.hstack(icon_box("user-round", size=16, box="34px"),
                          rx.text("Your profile", weight="bold"), align="center"),
                rx.data_list.root(
                    rx.foreach(
                        AppState.profile_rows,
                        lambda row: rx.data_list.item(
                            rx.data_list.label(row[0], min_width="120px"),
                            rx.data_list.value(row[1], style={"text_transform": "capitalize"}),
                        ),
                    ),
                    size="2",
                ),
                spacing="3",
            ),
            size="2",
        ),
        rx.vstack(
            rx.card(
                rx.vstack(
                    rx.hstack(icon_box("history", size=16, box="34px"),
                              rx.text("Plan history", weight="bold"), align="center"),
                    rx.foreach(
                        AppState.changelog,
                        lambda entry: rx.hstack(
                            rx.icon("git-commit-horizontal", size=16, color=rx.color("accent", 9)),
                            rx.text(entry, size="2"),
                            align="center",
                        ),
                    ),
                    spacing="3",
                ),
                size="2",
                width="100%",
            ),
            rx.card(
                rx.vstack(
                    rx.hstack(icon_box("book-open", size=16, box="34px"),
                              rx.text("Knowledge used", weight="bold"), align="center"),
                    rx.text(
                        "Retrieved from the Profe knowledge base (hybrid search):",
                        size="1", color_scheme="gray",
                    ),
                    rx.flex(
                        rx.foreach(
                            AppState.sources,
                            lambda s: rx.badge(s, variant="surface", color_scheme="gray"),
                        ),
                        wrap="wrap",
                        gap="0.5rem",
                    ),
                    spacing="3",
                ),
                size="2",
                width="100%",
            ),
            spacing="3",
            width="100%",
        ),
        columns=rx.breakpoints(initial="1", lg="2"),
        gap="0.75rem",
        width="100%",
    )


# ---------------------------------------------------------------------------- page
def tab_trigger(value: str, icon: str, label: str) -> rx.Component:
    return rx.tabs.trigger(
        rx.hstack(rx.icon(icon, size=16), rx.text(label), align="center", spacing="2"),
        value=value,
    )


def plan_view() -> rx.Component:
    return rx.vstack(
        rx.hstack(
            rx.vstack(
                section_label("YOUR PLAN"),
                rx.heading(AppState.goal_label, size="7", letter_spacing="-0.02em"),
                rx.text(
                    AppState.split, " · ", AppState.meals.length(), " meals a day",
                    color_scheme="gray", size="2",
                ),
                spacing="1",
            ),
            width="100%",
            align="end",
        ),
        macro_overview(),
        rx.tabs.root(
            rx.tabs.list(
                tab_trigger("nutrition", "salad", "Nutrition"),
                tab_trigger("training", "dumbbell", "Training"),
                tab_trigger("profile", "user-round", "Profile & history"),
                size="2",
            ),
            rx.tabs.content(nutrition_tab(), value="nutrition", padding_top="1.25em"),
            rx.tabs.content(training_tab(), value="training", padding_top="1.25em"),
            rx.tabs.content(profile_tab(), value="profile", padding_top="1.25em"),
            value=AppState.tab,
            on_change=AppState.set_tab,
            width="100%",
        ),
        spacing="5",
        width="100%",
        max_width="1100px",
        margin="0 auto",
    )


def empty_plan() -> rx.Component:
    return rx.center(
        rx.vstack(
            icon_box("clipboard-list", size=28, box="64px"),
            rx.heading("No plan yet", size="6"),
            rx.text(
                "Take the 2-minute survey and Profe builds your nutrition and training "
                "plan. You can still ask anything in the chat.",
                color_scheme="gray",
                text_align="center",
                max_width="380px",
            ),
            rx.button(
                rx.icon("sparkles", size=16), "Build my plan", size="3",
                on_click=AppState.retake_survey,
            ),
            align="center",
            spacing="3",
        ),
        height="100%",
        min_height="60vh",
    )


def plan_panel() -> rx.Component:
    return rx.box(
        rx.cond(AppState.has_plan, plan_view(), empty_plan()),
        flex="1",
        height="100%",
        overflow_y="auto",
        padding=rx.breakpoints(initial="1.25em", md="2em"),
    )
