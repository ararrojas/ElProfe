"""Turn the model's raw `[file#section]` citations into numbered references.

The coach cites passages inline as `[technique/pull_up.md#progressions-for-beginners]`, and
the model tends to repeat the same tag after every sentence. Shown raw, that clutters the
answer. This deterministic pass (no LLM) runs in the guardrail on every final answer:

- each distinct source gets a number, in order of first appearance: `[1]`, `[2]`…
- a number is shown at most once per line (paragraph or list item);
- tags without a folder (`deadlift.md#setup`) are matched to the retrieved sources;
- a short **Sources** list is appended, using the real section titles when known;
- tags that name no file (`[plan_editor#section]`, `[plan_editor]`) are dropped.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import PurePosixPath
from typing import Any

_REF = r"[\w./-]+\.md(?:#[^\],;\s]*)?"
CITATION = re.compile(rf"\s*\[\s*({_REF}(?:\s*[,;]\s*{_REF})*)\s*\]")
# A tag that is not a file ("[plan_editor#section]", "[plan_editor]"): never a source.
AGENTS = "plan_editor|plan_nutrition|plan_training|nutrition|coach|supervisor|synthesizer"
BOGUS = re.compile(rf"\s*\[\s*(?:[\w-]+#[^\]\s]*|(?:{AGENTS}))\s*\]")


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _resolve(ref: str, sources: list[dict[str, Any]]) -> tuple[str, str]:
    """(file, section label) for one `file#anchor` reference."""
    file, _, anchor = ref.partition("#")
    candidates = [s for s in sources if s.get("file") == file] or [
        s for s in sources if PurePosixPath(str(s.get("file", ""))).name == PurePosixPath(file).name
    ]
    if candidates:
        file = str(candidates[0]["file"])
    if not anchor:
        return file, ""
    wanted = _norm(anchor)
    for source in candidates:
        section = str(source.get("section", ""))
        parts = [p.strip() for p in section.split(">")]
        if wanted in {_norm(section), *(_norm(p) for p in parts)} or _norm(section).endswith(
            wanted
        ):
            return file, " › ".join(parts)
    return file, anchor.replace("-", " ").strip().capitalize()


def format_citations(text: str, sources: Iterable[dict[str, Any]] = ()) -> str:
    """Replace inline `[file#section]` tags with `[n]` and append a Sources list."""
    text = BOGUS.sub("", text)
    known = list(sources)
    numbers: dict[tuple[str, str], int] = {}

    def number(ref: str) -> int:
        key = _resolve(ref.strip(), known)
        return numbers.setdefault(key, len(numbers) + 1)

    lines = []
    for line in text.split("\n"):
        shown: set[int] = set()

        def replace(match: re.Match[str], shown: set[int] = shown) -> str:
            refs = re.split(r"\s*[,;]\s*", match.group(1))
            fresh = [n for n in dict.fromkeys(number(r) for r in refs) if n not in shown]
            shown.update(fresh)
            return f" [{', '.join(map(str, fresh))}]" if fresh else ""

        lines.append(CITATION.sub(replace, line))

    if not numbers:
        return text
    refs = [
        f"[{n}] `{file}`" + (f" · {section}" if section else "")
        for (file, section), n in numbers.items()
    ]
    return "\n".join(lines).rstrip() + "\n\n**Sources**  \n" + "  \n".join(refs)
