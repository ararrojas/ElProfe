"""Async tool-calling loop shared by the specialist agents.

Specialists get a narrow context (the supervisor's instruction + the user profile), not
the whole conversation. Tool errors, including Pydantic validation errors on the
arguments, are returned to the model as data so it can correct itself instead of
crashing the request (pattern ported from the M5 library agent's tools).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, ValidationError

from fitcoach.llm import message_text

log = logging.getLogger(__name__)


class ToolRecord(BaseModel):
    name: str
    args: dict[str, Any]
    ok: bool
    result: dict[str, Any] = Field(default_factory=dict)


class SpecialistRun(BaseModel):
    text: str
    tool_records: list[ToolRecord]

    def results_of(self, tool: str) -> list[dict[str, Any]]:
        return [r.result for r in self.tool_records if r.name == tool and r.ok]


def _error_payload(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, ValidationError):
        return {
            "error": "invalid_arguments",
            "details": [
                {"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]}
                for e in exc.errors(include_url=False)
            ],
            "hint": "Fix the arguments using the details, or ask the user for the correct value.",
        }
    return {"error": type(exc).__name__, "message": str(exc)[:300]}


async def execute_tool(tool: BaseTool, args: dict[str, Any]) -> ToolRecord:
    try:
        result = await tool.ainvoke(args)
    except Exception as exc:  # noqa: BLE001 - every failure goes back to the model as data
        log.info("tool %s failed: %s", tool.name, exc)
        return ToolRecord(name=tool.name, args=args, ok=False, result=_error_payload(exc))
    payload = result if isinstance(result, dict) else {"result": result}
    return ToolRecord(name=tool.name, args=args, ok=True, result=payload)


async def run_specialist(
    llm: BaseChatModel,
    tools: list[BaseTool],
    system_prompt: str,
    task: str,
    max_iterations: int,
) -> SpecialistRun:
    by_name = {t.name: t for t in tools}
    model = llm.bind_tools(tools)
    messages: list[BaseMessage] = [SystemMessage(system_prompt), HumanMessage(task)]
    records: list[ToolRecord] = []

    for _ in range(max_iterations):
        reply = await model.ainvoke(messages)
        messages.append(reply)
        if not isinstance(reply, AIMessage) or not reply.tool_calls:
            return SpecialistRun(text=message_text(reply), tool_records=records)
        for call in reply.tool_calls:
            tool = by_name.get(call["name"])
            if tool is None:
                record = ToolRecord(
                    name=call["name"],
                    args=call["args"],
                    ok=False,
                    result={"error": "unknown_tool", "available": sorted(by_name)},
                )
            else:
                record = await execute_tool(tool, call["args"])
            records.append(record)
            messages.append(
                ToolMessage(
                    content=json.dumps(record.result, default=str),
                    tool_call_id=call["id"] or call["name"],
                    name=call["name"],
                    status="success" if record.ok else "error",
                )
            )

    # Iteration budget exhausted: ask for a final answer without tools.
    messages.append(HumanMessage("Tool budget exhausted. Answer now with what you have."))
    reply = await llm.ainvoke(messages)
    return SpecialistRun(text=message_text(reply), tool_records=records)
