from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver

from fitcoach.api.main import create_app
from fitcoach.config import Settings
from fitcoach.graph.builder import build_graph
from fitcoach.rag.retriever import HybridRetriever
from fitcoach.service import ChatService
from tests.fakes import ScriptedChatModel, tool_call
from tests.test_graph import PROFILE_78KG, route


def nutrition_script() -> ScriptedChatModel:
    return ScriptedChatModel(
        structured=[PROFILE_78KG, route("nutrition"), route("synthesizer")],
        chat=[tool_call("calculate_macros", PROFILE_78KG), "2995 kcal", "Eat about 2995 kcal."],
    )


@pytest.fixture
async def client(
    retriever: HybridRetriever, settings: Settings
) -> AsyncIterator[httpx.AsyncClient]:
    graph = build_graph(nutrition_script(), retriever, InMemorySaver(), settings)
    app: FastAPI = create_app(service=ChatService(graph, settings), settings=settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


async def test_health_and_ready(client: httpx.AsyncClient) -> None:
    assert (await client.get("/health")).json() == {"status": "ok"}
    ready = (await client.get("/ready")).json()
    assert ready["status"] == "ready"


async def test_chat_returns_typed_response(client: httpx.AsyncClient) -> None:
    r = await client.post("/v1/chat", json={"session_id": "api-1", "message": "78 kg..."})
    assert r.status_code == 200
    body = r.json()
    assert body["route"] == ["nutrition", "synthesizer", "guardrail"]
    assert body["macros"]["target_kcal"] == 2995
    assert body["profile"]["weight_kg"] == 78

    profile = (await client.get("/v1/sessions/api-1/profile")).json()
    assert profile["macros"]["target_kcal"] == 2995
    history = (await client.get("/v1/sessions/api-1/history")).json()
    assert [m["role"] for m in history["messages"]] == ["user", "assistant"]


@pytest.mark.parametrize(
    "payload",
    [
        {"session_id": "bad id!", "message": "hi"},
        {"session_id": "ok", "message": ""},
        {"session_id": "ok", "message": "x" * 2001},
        {"message": "missing session"},
    ],
)
async def test_invalid_requests_get_422(client: httpx.AsyncClient, payload: dict[str, str]) -> None:
    assert (await client.post("/v1/chat", json=payload)).status_code == 422


async def test_stream_emits_route_then_done(client: httpx.AsyncClient) -> None:
    async with client.stream(
        "POST", "/v1/chat/stream", json={"session_id": "api-2", "message": "78 kg..."}
    ) as r:
        raw = "".join([chunk async for chunk in r.aiter_text()])
    events = [
        (block.split("\n")[0].removeprefix("event: "), json.loads(block.split("data: ", 1)[1]))
        for block in raw.strip().split("\n\n")
    ]
    names = [name for name, _ in events]
    assert names[0] == "route" and names[-1] == "done"
    assert events[-1][1]["data"]["macros"]["target_kcal"] == 2995


async def test_delete_session(client: httpx.AsyncClient) -> None:
    await client.post("/v1/chat", json={"session_id": "api-3", "message": "78 kg..."})
    assert (await client.delete("/v1/sessions/api-3")).status_code == 204
    history = (await client.get("/v1/sessions/api-3/history")).json()
    assert history["messages"] == []


class _Overloaded(Exception):
    code = 503


async def test_provider_overload_maps_to_503(
    retriever: HybridRetriever, settings: Settings
) -> None:
    graph = build_graph(nutrition_script(), retriever, InMemorySaver(), settings)
    svc = ChatService(graph, settings)

    async def boom(*_: object) -> None:
        raise _Overloaded("busy")

    svc.chat = boom  # type: ignore[method-assign,assignment]
    app = create_app(service=svc, settings=settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            r = await c.post("/v1/chat", json={"session_id": "x", "message": "hi"})
    assert r.status_code == 503 and r.json()["error"] == "llm_unavailable"


async def test_plan_endpoint_validates_survey(client: httpx.AsyncClient) -> None:
    r = await client.post("/v1/sessions/s1/plan", json={"sex": "male", "age": 12})
    assert r.status_code == 422
    assert (await client.get("/v1/sessions/s1/plan")).json()["plan"] is None
