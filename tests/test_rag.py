from __future__ import annotations

from pathlib import Path

import pytest

from fitcoach.rag.corpus import chunk_document, load_corpus, split_front_matter
from fitcoach.rag.retriever import HybridRetriever, SearchFilters
from tests.conftest import KNOWLEDGE


def test_every_document_has_valid_front_matter() -> None:
    chunks = load_corpus(KNOWLEDGE)
    files = {c.file for c in chunks}
    assert len(files) >= 15
    assert {c.meta.category for c in chunks} == {
        "technique",
        "training",
        "routines",
        "nutrition",
        "safety",
    }


def test_chunks_keep_header_path_and_metadata() -> None:
    chunks = chunk_document(KNOWLEDGE / "technique" / "squat.md", KNOWLEDGE)
    sections = [c.section for c in chunks]
    assert "Back Squat > Common mistakes" in sections
    assert all(c.meta.exercises == ["squat"] for c in chunks)
    assert chunks[0].file == "technique/squat.md"


def test_missing_front_matter_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        split_front_matter("# no front matter")


async def test_hybrid_search_finds_the_right_document(retriever: HybridRetriever) -> None:
    hits = await retriever.search("deadlift rounded lower back bar drifting away")
    assert hits[0].file == "technique/deadlift.md"


async def test_level_filter_excludes_other_programs(retriever: HybridRetriever) -> None:
    hits = await retriever.search(
        "weekly routine program", SearchFilters(category="routines", level="beginner")
    )
    assert hits
    assert {h.file for h in hits} == {"routines/full_body_beginner.md"}


async def test_exercise_filter(retriever: HybridRetriever) -> None:
    hits = await retriever.search("common mistakes", SearchFilters(exercise="bench_press"))
    assert hits[0].file == "technique/bench_press.md"
    # Only documents tagged with bench_press may come back (technique + the routines using it).
    assert {h.file for h in hits} <= {
        "technique/bench_press.md",
        "routines/full_body_beginner.md",
        "routines/upper_lower_intermediate.md",
        "routines/push_pull_legs_advanced.md",
    }
