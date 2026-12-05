"""Index the knowledge base: `python -m fitcoach.rag.ingest`.

Run by the one-shot `ingest` service in docker compose before the API starts. It retries
until Qdrant answers, then recreates the collection (the corpus is small; a full rebuild
keeps it consistent with the Markdown files).
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from fitcoach.config import get_settings
from fitcoach.rag.corpus import load_corpus
from fitcoach.rag.retriever import HybridRetriever, build_client, build_embedder
from fitcoach.recipes import get_recipe_book

log = logging.getLogger("fitcoach.ingest")


async def wait_for_qdrant(retriever: HybridRetriever, attempts: int = 30) -> None:
    for attempt in range(1, attempts + 1):
        try:
            await retriever.client.get_collections()
            return
        except Exception as exc:  # noqa: BLE001 - any connection error means "not yet"
            log.info("waiting for Qdrant (%d/%d): %s", attempt, attempts, exc)
            await asyncio.sleep(2)
    raise RuntimeError("Qdrant did not become available")


async def ingest(skip_if_ready: bool = False) -> int:
    settings = get_settings()
    chunks = load_corpus(settings.knowledge_dir) + get_recipe_book().chunks()
    retriever = HybridRetriever(
        build_client(settings), build_embedder(settings), settings.qdrant_collection
    )
    try:
        await wait_for_qdrant(retriever)
        if skip_if_ready and await retriever.is_ready():
            log.info("collection %s already indexed, skipping", settings.qdrant_collection)
            return 0
        await retriever.recreate_collection()
        count = await retriever.index(chunks)
        log.info("indexed %d chunks into %s", count, settings.qdrant_collection)
        return count
    finally:
        await retriever.client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Index the knowledge base and recipes.")
    parser.add_argument("--skip-if-ready", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=get_settings().log_level, format="%(levelname)s %(name)s %(message)s")
    asyncio.run(ingest(skip_if_ready=args.skip_if_ready))


if __name__ == "__main__":
    main()
