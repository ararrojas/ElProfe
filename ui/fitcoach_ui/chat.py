"""The chat side panel: ask questions or change the plan in plain language."""

from __future__ import annotations

import reflex as rx

from fitcoach_ui.common import icon_box
from fitcoach_ui.state import SUGGESTIONS, AppState


def bubble(message: rx.Var[dict[str, str]]) -> rx.Component:
    is_user = message["role"] == "user"
    return rx.cond(
        is_user,
        rx.box(
            rx.text(message["content"], size="2", white_space="pre-wrap"),
            align_self="flex-end",
            max_width="85%",
            padding="0.6em 0.9em",
            border_radius="14px 14px 4px 14px",
            background=rx.color("accent", 9),
            color="white",
        ),
        rx.hstack(
            rx.center(
                rx.icon("dumbbell", size=14, color="white"),
                width="26px",
                height="26px",
                min_width="26px",
                border_radius="8px",
                background=rx.color("accent", 9),
                margin_top="2px",
            ),
            rx.box(
                rx.cond(
                    message["content"] == "",
                    rx.hstack(
                        rx.spinner(size="2"),
                        rx.text("Thinking…", size="2", color_scheme="gray"),
                        align="center",
                    ),
                    rx.markdown(message["content"], font_size="14px"),
                ),
                padding="0.5em 0.9em",
                border_radius="4px 14px 14px 14px",
                background=rx.color("gray", 3),
                max_width="100%",
                overflow_x="auto",
                class_name="chat-md",
            ),
            align="start",
            spacing="2",
            max_width="92%",
        ),
    )


def empty_chat() -> rx.Component:
    return rx.vstack(
        icon_box("message-circle", size=22, box="48px"),
        rx.text("Ask me anything", weight="bold"),
        rx.text(
            rx.cond(
                AppState.has_plan,
                "Change foods, days or exercises, or ask why something is in your plan.",
                "Technique, routines, calories… or build your plan first.",
            ),
            size="2",
            color_scheme="gray",
            text_align="center",
        ),
        align="center",
        spacing="2",
        padding="2em 1em",
        margin="auto",
    )


def chat_panel() -> rx.Component:
    return rx.vstack(
        rx.hstack(
            icon_box("message-circle", size=16, box="32px"),
            rx.vstack(
                rx.text("Coach chat", weight="bold", size="3"),
                rx.text("Your changes update the plan live", size="1", color_scheme="gray"),
                spacing="0",
            ),
            align="center",
            width="100%",
            padding="1em 1.25em",
            border_bottom=f"1px solid {rx.color('gray', 4)}",
        ),
        rx.auto_scroll(
            rx.cond(AppState.messages.length() == 0, empty_chat()),
            rx.vstack(rx.foreach(AppState.messages, bubble), spacing="3", width="100%"),
            flex="1",
            width="100%",
            padding="1em 1.25em",
        ),
        rx.vstack(
            rx.cond(
                AppState.route.length() > 0,
                rx.hstack(
                    rx.icon("git-branch", size=14, color=rx.color("gray", 9)),
                    rx.flex(
                        rx.foreach(
                            AppState.route,
                            lambda step: rx.badge(step, variant="soft", size="1", radius="full"),
                        ),
                        wrap="wrap",
                        gap="0.25rem",
                    ),
                    align="center",
                    width="100%",
                ),
            ),
            rx.cond(
                AppState.chat_error != "",
                rx.callout(
                    AppState.chat_error, icon="triangle-alert", color_scheme="red",
                    size="1", width="100%",
                ),
            ),
            rx.cond(
                AppState.has_plan & ~AppState.loading,
                rx.flex(
                    *[
                        rx.button(
                            text, size="1", variant="surface", radius="full",
                            color_scheme="gray", on_click=AppState.ask(text),
                        )
                        for text in SUGGESTIONS
                    ],
                    wrap="wrap",
                    gap="0.5rem",
                ),
            ),
            rx.form(
                rx.hstack(
                    rx.input(
                        value=AppState.question,
                        on_change=AppState.set_question,
                        placeholder=rx.cond(
                            AppState.has_plan,
                            "e.g. swap the salmon for chicken",
                            "Ask about training or nutrition…",
                        ),
                        size="3",
                        radius="full",
                        flex="1",
                        disabled=AppState.loading,
                    ),
                    rx.icon_button(
                        rx.icon("arrow-up", size=18),
                        type="submit",
                        size="3",
                        radius="full",
                        loading=AppState.loading,
                    ),
                    width="100%",
                    align="center",
                ),
                on_submit=AppState.send,
                reset_on_submit=False,
                width="100%",
            ),
            spacing="2",
            width="100%",
            padding="0.75em 1.25em 1.25em",
            border_top=f"1px solid {rx.color('gray', 4)}",
        ),
        width=rx.breakpoints(initial="100%", md="420px"),
        min_width=rx.breakpoints(initial="0", md="380px"),
        height=rx.breakpoints(initial="70vh", md="100%"),
        spacing="0",
        border_left=f"1px solid {rx.color('gray', 4)}",
        background=rx.color("gray", 2),
    )
