"""Load the Markdown knowledge base and split it into header-aware chunks with metadata.

Each file starts with YAML front matter:

    ---
    title: Back Squat
    category: technique            # technique | training | routines | nutrition | safety
                                   # (recipes come from fitcoach.recipes)
    level: [beginner, intermediate, advanced]
    exercises: [squat]
    muscle_groups: [quads, glutes]
    ---
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

Category = Literal["technique", "training", "routines", "nutrition", "safety", "recipes"]
Level = Literal["beginner", "intermediate", "advanced"]

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]
MAX_CHUNK_CHARS = 1200


def _all_levels() -> list[Level]:
    return ["beginner", "intermediate", "advanced"]


class DocMeta(BaseModel):
    title: str
    category: Category
    level: list[Level] = Field(default_factory=_all_levels)
    exercises: list[str] = Field(default_factory=list)
    muscle_groups: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class Chunk(BaseModel):
    id: str
    file: str
    section: str
    text: str
    meta: DocMeta

    def embedding_text(self) -> str:
        """Title + section path give each chunk context that the raw body lacks."""
        return f"{self.meta.title} — {self.section}\n\n{self.text}"

    def payload(self) -> dict[str, object]:
        return {
            "file": self.file,
            "section": self.section,
            "text": self.text,
            "title": self.meta.title,
            "category": self.meta.category,
            "level": self.meta.level,
            "exercises": self.meta.exercises,
            "muscle_groups": self.meta.muscle_groups,
        }


def split_front_matter(raw: str) -> tuple[dict[str, object], str]:
    if not raw.startswith("---"):
        raise ValueError("missing YAML front matter")
    _, header, body = raw.split("---", 2)
    data = yaml.safe_load(header) or {}
    if not isinstance(data, dict):
        raise ValueError("front matter must be a mapping")
    return data, body.strip()


def chunk_document(path: Path, root: Path) -> list[Chunk]:
    meta_raw, body = split_front_matter(path.read_text(encoding="utf-8"))
    meta = DocMeta.model_validate(meta_raw)
    rel = path.relative_to(root).as_posix()

    sections = MarkdownHeaderTextSplitter(HEADERS, strip_headers=True).split_text(body)
    splitter = RecursiveCharacterTextSplitter(chunk_size=MAX_CHUNK_CHARS, chunk_overlap=150)
    chunks: list[Chunk] = []
    for section in sections:
        heading = (
            " > ".join(
                str(section.metadata[key]) for key in ("h1", "h2", "h3") if key in section.metadata
            )
            or meta.title
        )
        for piece in splitter.split_text(section.page_content):
            digest = hashlib.sha1(f"{rel}|{heading}|{piece}".encode()).hexdigest()
            chunks.append(Chunk(id=digest, file=rel, section=heading, text=piece, meta=meta))
    return chunks


def load_corpus(root: Path) -> list[Chunk]:
    files = sorted(root.rglob("*.md"))
    if not files:
        raise FileNotFoundError(f"no Markdown files under {root}")
    return [chunk for path in files for chunk in chunk_document(path, root)]
