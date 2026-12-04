"""Checkpointer factory.

`redis` (default, used in docker compose): `AsyncRedisSaver` on Redis 8, with a TTL that is
refreshed on read, so active conversations survive API restarts and stale ones expire
(ported from the M7 production API). `memory` is for tests and quick local runs.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from fitcoach.config import Settings


@asynccontextmanager
async def open_checkpointer(settings: Settings) -> AsyncIterator[BaseCheckpointSaver[Any]]:
    if settings.checkpointer == "memory":
        yield InMemorySaver()
        return

    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    async with AsyncRedisSaver.from_conn_string(
        settings.redis_url,
        ttl={"default_ttl": settings.checkpoint_ttl_min, "refresh_on_read": True},
    ) as saver:
        await saver.asetup()
        yield saver
