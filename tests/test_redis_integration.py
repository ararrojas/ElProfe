"""Persistence across a real restart with the real AsyncRedisSaver.

Needs a Redis 8 (the compose one works; RediSearch only supports db 0):
    docker compose up -d redis && REDIS_TEST_URL=redis://localhost:6380/0 pytest -k redis
"""

from __future__ import annotations

import os
import uuid

import pytest

from fitcoach.config import Settings
from fitcoach.graph.builder import build_graph
from fitcoach.graph.checkpointer import open_checkpointer
from fitcoach.rag.retriever import HybridRetriever
from fitcoach.service import ChatService
from tests.fakes import ScriptedChatModel, tool_call
from tests.test_graph import PROFILE_78KG, route

REDIS_URL = os.getenv("REDIS_TEST_URL")
pytestmark = pytest.mark.skipif(not REDIS_URL, reason="set REDIS_TEST_URL to run")


async def test_conversation_survives_process_restart(
    retriever: HybridRetriever, settings: Settings
) -> None:
    cfg = settings.model_copy(update={"checkpointer": "redis", "redis_url": REDIS_URL})
    session = f"it-{uuid.uuid4().hex[:8]}"

    first = ScriptedChatModel(
        structured=[PROFILE_78KG, route("nutrition"), route("synthesizer")],
        chat=[tool_call("calculate_macros", PROFILE_78KG), "2995 kcal", "Eat ~2995 kcal."],
    )
    async with open_checkpointer(cfg) as saver:  # process 1
        svc = ChatService(build_graph(first, retriever, saver, cfg), cfg)
        await svc.chat(session, "78 kg, 175 cm, 28, male, moderate, gain muscle")

    second = ScriptedChatModel(structured=[{}, route("synthesizer")], chat=["Welcome back!"])
    async with open_checkpointer(cfg) as saver:  # process 2: new connection, new graph
        svc = ChatService(build_graph(second, retriever, saver, cfg), cfg)
        res = await svc.chat(session, "Do you remember me?")
        assert res.profile.weight_kg == 78 and res.profile.goal == "gain_muscle"
        history = await svc.history(session)
        assert len(history.messages) == 4
        assert (await svc.profile(session)).macros is not None
        await svc.delete(session)
        assert (await svc.history(session)).messages == []
