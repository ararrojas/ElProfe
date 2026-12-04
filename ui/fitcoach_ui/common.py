"""Small building blocks shared by every screen."""

from __future__ import annotations

import reflex as rx

from fitcoach_ui.state import AppState


def icon_box(name: str, color: str = "accent", size: int = 18, box: str = "36px") -> rx.Component:
    return rx.center(
        rx.icon(name, size=size),
        width=box,
        height=box,
        min_width=box,
        border_radius="10px",
        background=rx.color(color, 3),
        color=rx.color(color, 11),
    )


def logo() -> rx.Component:
    return rx.hstack(
        rx.center(
            rx.icon("dumbbell", size=20, color="white"),
            width="36px",
            height="36px",
            border_radius="10px",
            background=f"linear-gradient(135deg, {rx.color('accent', 9)}, {rx.color('accent', 11)})",
            box_shadow=f"0 4px 14px {rx.color('accent', 6)}",
        ),
        rx.text("FitCoach", size="5", weight="bold", letter_spacing="-0.02em"),
        align="center",
        spacing="2",
    )


def header() -> rx.Component:
    return rx.hstack(
        logo(),
        rx.spacer(),
        rx.cond(
            AppState.has_plan,
            rx.badge(
                rx.icon("sparkles", size=12), "Plan v", AppState.plan_version,
                variant="soft", radius="full", size="2",
            ),
        ),
        rx.cond(
            AppState.view == "dashboard",
            rx.button(
                rx.icon("clipboard-list", size=16),
                rx.cond(AppState.has_plan, "Retake survey", "Take the survey"),
                variant="soft",
                size="2",
                on_click=AppState.retake_survey,
            ),
        ),
        rx.tooltip(
            rx.link(
                rx.icon_button(rx.icon("activity", size=18), variant="ghost", size="2"),
                href=AppState.phoenix_url,
                is_external=True,
            ),
            content="Agent traces in Phoenix",
        ),
        rx.tooltip(
            rx.icon_button(
                rx.icon("rotate-ccw", size=18),
                variant="ghost",
                size="2",
                on_click=AppState.reset_session,
            ),
            content="Start over with a new session",
        ),
        rx.color_mode.button(variant="ghost", size="2"),
        width="100%",
        height="64px",
        padding_x="1.5em",
        align="center",
        spacing="3",
        border_bottom=f"1px solid {rx.color('gray', 4)}",
        background=rx.color("gray", 1),
        position="sticky",
        top="0",
        z_index="10",
    )


def section_label(text: str) -> rx.Component:
    return rx.text(
        text, size="1", weight="bold", color=rx.color("accent", 11), letter_spacing="0.08em"
    )
