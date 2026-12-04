"""Application service: runs conversation turns on the graph. The API layer only adapts HTTP.

Holds the turn-level concerns: thread config, tracing session/root span, recursion-limit
recovery (ported from the M5 library agent's `ejecucion.py`) and mapping the final state to
the typed `ChatResponse`.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError

from fitcoach.api.schemas import (
    ChatResponse,
    HistoryMessage,
    HistoryResponse,
    PlanResponse,
    ProfileResponse,
    StreamEvent,
)
from fitcoach.config import Settings
from fitcoach.domain import FitnessPlan, IntakeForm, MacroResult, Source, UserProfile
from fitcoach.graph.builder import FitCoachGraph
from fitcoach.graph.state import FitCoachState
from fitcoach.llm import message_text
from fitcoach.observability import backend, root_span, session_context

log = logging.getLogger(__name__)

RECURSION_MESSAGE = (
    "I hit my reasoning-step limit before reaching a confident answer. "
    "Could you rephrase or split the question?"
)


PROGRESS_NODES = ("plan_nutrition", "plan_training", "plan_finalize", "plan_editor")


def _span_input(inputs: FitCoachState) -> dict[str, Any]:
    message = inputs["messages"][0]
    return {"mode": inputs.get("mode", "chat"), "message": message_text(message)}


class ChatService:
    def __init__(self, graph: FitCoachGraph, settings: Settings) -> None:
        self.graph = graph
        self.settings = settings

    def _config(self, session_id: str) -> RunnableConfig:
        return {
            "configurable": {"thread_id": session_id},
            "recursion_limit": self.settings.recursion_limit,
            "metadata": {"session_id": session_id},
        }

    # ------------------------------------------------------------------ turns
    @staticmethod
    def _chat_input(message: str) -> FitCoachState:
        return {"messages": [HumanMessage(message)], "mode": "chat", "intake": None}

    @staticmethod
    def _plan_input(intake: IntakeForm) -> FitCoachState:
        return {
            "messages": [HumanMessage(intake.summary())],
            "mode": "build_plan",
            "intake": intake.model_dump(),
        }

    async def chat(self, session_id: str, message: str) -> ChatResponse:
        return await self._run(session_id, self._chat_input(message), "chat_turn")

    async def build_plan(self, session_id: str, intake: IntakeForm) -> ChatResponse:
        return await self._run(session_id, self._plan_input(intake), "build_plan")

    def stream(self, session_id: str, message: str) -> AsyncIterator[StreamEvent]:
        return self._stream(session_id, self._chat_input(message), "chat_turn_stream")

    def stream_plan(self, session_id: str, intake: IntakeForm) -> AsyncIterator[StreamEvent]:
        return self._stream(session_id, self._plan_input(intake), "build_plan_stream")

    async def _run(self, session_id: str, inputs: FitCoachState, name: str) -> ChatResponse:
        config = self._config(session_id)
        with session_context(session_id):
            async with root_span(name, {"session_id": session_id, **_span_input(inputs)}) as span:
                try:
                    await self.graph.ainvoke(inputs, config)
                except GraphRecursionError:
                    await self._close_cut_turn(config)
                except Exception:
                    await self._discard_failed_turn(config)
                    raise
                response = await self._response(session_id)
                span["output"] = response.model_dump()
        return response

    async def _stream(
        self, session_id: str, inputs: FitCoachState, name: str
    ) -> AsyncIterator[StreamEvent]:
        """Yield route/progress updates and synthesizer tokens, then the full response."""
        config = self._config(session_id)
        with session_context(session_id):
            async with root_span(name, {"session_id": session_id, **_span_input(inputs)}) as span:
                try:
                    async for mode, payload in self.graph.astream(
                        inputs,
                        config,
                        stream_mode=["updates", "messages"],
                    ):
                        event = self._to_event(mode, payload)
                        if event is not None:
                            yield event
                except GraphRecursionError:
                    await self._close_cut_turn(config)
                except Exception:
                    await self._discard_failed_turn(config)
                    raise
                response = await self._response(session_id)
                span["output"] = response.model_dump()
        yield StreamEvent(event="done", data=response.model_dump(mode="json"))

    @staticmethod
    def _to_event(mode: str, payload: Any) -> StreamEvent | None:
        if mode == "messages":
            chunk, meta = payload
            if meta.get("langgraph_node") == "synthesizer" and isinstance(chunk, AIMessageChunk):
                text = message_text(chunk)
                if text:
                    return StreamEvent(event="token", data={"text": text})
        elif mode == "updates":
            for node, update in payload.items():
                if node == "supervisor" and update:
                    return StreamEvent(event="route", data={"next": update.get("next_agent")})
                if node in PROGRESS_NODES:
                    return StreamEvent(event="route", data={"next": node, "done": True})
        return None

    async def _close_cut_turn(self, config: RunnableConfig) -> None:
        """Leave a consistent state if the turn hit the recursion limit."""
        log.warning("recursion limit hit for %s", config["configurable"]["thread_id"])
        await self.graph.aupdate_state(
            config,
            {"final_answer": RECURSION_MESSAGE, "messages": [AIMessage(RECURSION_MESSAGE)]},
            as_node="guardrail",
        )

    async def _discard_failed_turn(self, config: RunnableConfig) -> None:
        """A turn that crashed (e.g. the LLM provider is down) must leave no unanswered
        message behind: remove it, so the user can simply send it again."""
        try:
            snapshot = await self.graph.aget_state(config)
            messages = (snapshot.values or {}).get("messages", [])
            if messages and isinstance(messages[-1], HumanMessage) and messages[-1].id:
                await self.graph.aupdate_state(
                    config, {"messages": [RemoveMessage(id=messages[-1].id)]}, as_node="guardrail"
                )
        except Exception:  # noqa: BLE001 - never hide the original error
            log.exception("could not clean up failed turn")

    # ------------------------------------------------------------------ reads
    async def _values(self, session_id: str) -> dict[str, Any]:
        snapshot = await self.graph.aget_state(self._config(session_id))
        return dict(snapshot.values or {})

    async def _response(self, session_id: str) -> ChatResponse:
        values = await self._values(session_id)
        sources: dict[tuple[str, str], Source] = {}
        for contribution in values.get("contributions", []):
            for src in contribution.get("sources", []):
                sources.setdefault((src["file"], src["section"]), Source.model_validate(src))
        used_nutrition = any(c["agent"] == "nutrition" for c in values.get("contributions", []))
        macros = values.get("macros") if used_nutrition else None
        plan = values.get("plan")
        return ChatResponse(
            session_id=session_id,
            plan=FitnessPlan.model_validate(plan) if plan else None,
            plan_changed=bool(values.get("plan_changed")),
            answer=values.get("final_answer", ""),
            route=values.get("route", []),
            sources=list(sources.values()),
            macros=MacroResult.model_validate(macros) if macros else None,
            profile=UserProfile.model_validate(values.get("profile") or {}),
            safety_flags=values.get("safety_flags", []),
            trace_url=self.settings.phoenix_ui_url if backend() == "phoenix" else None,
        )

    async def history(self, session_id: str) -> HistoryResponse:
        values = await self._values(session_id)
        messages = [
            HistoryMessage(
                role="user" if isinstance(m, HumanMessage) else "assistant",
                content=message_text(m),
            )
            for m in values.get("messages", [])
            if isinstance(m, HumanMessage | AIMessage)
        ]
        return HistoryResponse(
            session_id=session_id, summary=values.get("summary") or None, messages=messages
        )

    async def profile(self, session_id: str) -> ProfileResponse:
        values = await self._values(session_id)
        macros = values.get("macros")
        return ProfileResponse(
            session_id=session_id,
            profile=UserProfile.model_validate(values.get("profile") or {}),
            macros=MacroResult.model_validate(macros) if macros else None,
        )

    async def plan(self, session_id: str) -> PlanResponse:
        values = await self._values(session_id)
        plan = values.get("plan")
        return PlanResponse(
            session_id=session_id,
            plan=FitnessPlan.model_validate(plan) if plan else None,
            profile=UserProfile.model_validate(values.get("profile") or {}),
        )

    async def exists(self, session_id: str) -> bool:
        return bool(await self._values(session_id))

    async def delete(self, session_id: str) -> None:
        checkpointer = self.graph.checkpointer
        if checkpointer is not None and not isinstance(checkpointer, bool):
            await checkpointer.adelete_thread(session_id)
