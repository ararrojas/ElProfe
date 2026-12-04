"""Async client for the FitCoach API. The UI holds no business logic: it only calls the API."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

API_URL = os.getenv("FITCOACH_API_URL", "http://localhost:8080")
TIMEOUT = httpx.Timeout(180.0, connect=5.0)


def _error_detail(status: int, body: str) -> str:
    try:
        data = json.loads(body)
    except ValueError:
        return f"HTTP {status}"
    detail = data.get("detail")
    if isinstance(detail, list):  # FastAPI validation errors
        return "; ".join(f"{'.'.join(map(str, d['loc'][1:]))}: {d['msg']}" for d in detail)
    return str(detail or data.get("error") or f"HTTP {status}")


async def stream(path: str, payload: dict[str, Any]) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Yield (event, data) pairs from a Server-Sent Events endpoint."""
    async with (
        httpx.AsyncClient(base_url=API_URL, timeout=TIMEOUT) as client,
        client.stream("POST", path, json=payload) as response,
    ):
        if response.status_code != 200:
            body = (await response.aread()).decode()
            yield "error", {"detail": _error_detail(response.status_code, body)}
            return
        event = "message"
        async for line in response.aiter_lines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ").strip()
            elif line.startswith("data: "):
                payload_data = json.loads(line.removeprefix("data: "))
                yield event, payload_data.get("data", {})


def stream_chat(session_id: str, message: str) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    return stream("/v1/chat/stream", {"session_id": session_id, "message": message})


def stream_plan(session_id: str, intake: dict[str, Any]) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    return stream(f"/v1/sessions/{session_id}/plan/stream", intake)


async def get_json(path: str) -> dict[str, Any]:
    async with httpx.AsyncClient(base_url=API_URL, timeout=TIMEOUT) as client:
        response = await client.get(path)
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        return data
