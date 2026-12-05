"""Profe web UI (Reflex). A thin client of the Profe API.

Survey → plan building (streamed progress) → dashboard: the plan on the left, a chat on
the right that edits it.
"""

import reflex as rx

from profe_ui.chat import chat_panel
from profe_ui.common import header
from profe_ui.plan import plan_panel
from profe_ui.state import AppState
from profe_ui.survey import building, survey


def dashboard() -> rx.Component:
    return rx.flex(
        plan_panel(),
        chat_panel(),
        direction=rx.breakpoints(initial="column", md="row"),
        flex="1",
        width="100%",
        overflow=rx.breakpoints(initial="auto", md="hidden"),
    )


def loading() -> rx.Component:
    return rx.center(rx.spinner(size="3"), flex="1", width="100%")


def index() -> rx.Component:
    return rx.vstack(
        header(),
        rx.match(
            AppState.view,
            ("survey", survey()),
            ("building", building()),
            ("dashboard", dashboard()),
            loading(),
        ),
        height="100vh",
        spacing="0",
        background=rx.color("gray", 1),
    )


app = rx.App(
    stylesheets=[
        "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap",
        "/styles.css",
    ],
    style={"font_family": "Inter, system-ui, -apple-system, sans-serif"},
)
app.add_page(index, title="Profe — your training & nutrition plan", on_load=AppState.on_load)
