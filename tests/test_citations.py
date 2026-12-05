"""Numbered citations: the raw `[file#section]` tags from the model become `[n]` + Sources."""

from __future__ import annotations

from fitcoach.agents.citations import format_citations

SOURCES = [
    {"file": "technique/pull_up.md", "section": "Pull-Up and Chin-Up > Progressions for beginners"},
    {"file": "technique/deadlift.md", "section": "Conventional Deadlift > Common mistakes"},
]
PULL = "[technique/pull_up.md#pull-up-and-chin-up--progressions-for-beginners]"


def test_repeated_tag_in_one_item_is_shown_once() -> None:
    text = (
        f"- **Band-assisted:** loop a band {PULL}. Pull your shoulder blades down {PULL}. "
        f"Use thinner bands over time {PULL}."
    )
    out = format_citations(text, SOURCES)
    body, sources = out.split("\n\n**Sources**")
    assert body.count("[1]") == 1
    assert "pull_up.md#" not in body
    assert "[1] `technique/pull_up.md` · Pull-Up and Chin-Up › Progressions for beginners" in (
        sources
    )


def test_numbers_follow_first_appearance_and_repeat_per_paragraph() -> None:
    text = (
        f"Start with rows {PULL}.\n\n"
        "Brace your core [deadlift.md#common-mistakes].\n\n"
        f"Then add negatives {PULL}."
    )
    out = format_citations(text, SOURCES)
    assert "Start with rows [1]." in out
    assert "Brace your core [2]." in out  # folder-less tag resolved to the real file
    assert "Then add negatives [1]." in out
    assert "[2] `technique/deadlift.md` · Conventional Deadlift › Common mistakes" in out


def test_several_refs_in_one_bracket() -> None:
    out = format_citations(
        "Hinge, don't squat [technique/deadlift.md#common-mistakes, technique/pull_up.md].",
        SOURCES,
    )
    assert out.startswith("Hinge, don't squat [1, 2].")
    assert "[2] `technique/pull_up.md`\n" not in out  # no trailing junk on the last line
    assert out.endswith("[2] `technique/pull_up.md`")


def test_unknown_source_keeps_a_readable_label() -> None:
    out = format_citations("Rest 2-3 min [training/rest.md#rest-between-sets].")
    assert "Rest 2-3 min [1]." in out
    assert "[1] `training/rest.md` · Rest between sets" in out


def test_text_without_citations_is_unchanged() -> None:
    text = "Eat enough protein: [see your plan](#plan) and [1] stay as they are."
    assert format_citations(text, SOURCES) == text


def test_tags_that_name_no_file_are_dropped() -> None:
    out = format_citations("- Dinner: now the Cheeseburger Bowl recipe [plan_editor#section].")
    assert out == "- Dinner: now the Cheeseburger Bowl recipe."


def test_bare_agent_tags_are_dropped() -> None:
    assert format_citations("Snack: now the brownie [plan_editor].") == "Snack: now the brownie."
