"""Scripted chat model (ported from the M6 orchestrator's `tests/fake_llm.py`).

Only the LLM's decisions are scripted; the graph, tools, retriever, checkpointer and
guards are the real ones. Two queues: free-text/tool-call replies and structured outputs.
Structured outputs can also be queued per schema name (`by_schema`), which keeps scripts
deterministic when nodes run in parallel (the two plan generators).
"""

from __future__ import annotations

from collections import deque
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, PrivateAttr


def tool_call(name: str, args: dict[str, Any], call_id: str = "call-1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]
    )


class ScriptedChatModel(BaseChatModel):
    _chat: deque[AIMessage | str] = PrivateAttr()
    _structured: deque[dict[str, Any]] = PrivateAttr()
    _prompts: list[list[BaseMessage]] = PrivateAttr()
    _by_schema: dict[str, deque[dict[str, Any]]] = PrivateAttr()

    def __init__(
        self,
        chat: list[AIMessage | str] | None = None,
        structured: list[dict[str, Any]] | None = None,
        by_schema: dict[str, list[dict[str, Any]]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._chat = deque(chat or [])
        self._structured = deque(structured or [])
        self._prompts = []
        self._by_schema = {k: deque(v) for k, v in (by_schema or {}).items()}

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> ChatResult:
        self._prompts.append(messages)
        if not self._chat:
            raise AssertionError("scripted chat queue exhausted")
        msg = self._chat.popleft()
        if isinstance(msg, str):
            msg = AIMessage(content=msg)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:  # type: ignore[override]
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:  # type: ignore[override]
        def _next(_: Any) -> BaseModel:
            own = self._by_schema.get(schema.__name__)
            if own is not None:
                if not own:
                    raise AssertionError(f"scripted {schema.__name__} queue exhausted")
                return schema.model_validate(own.popleft())  # type: ignore[no-any-return]
            if not self._structured:
                raise AssertionError(f"scripted structured queue exhausted ({schema.__name__})")
            return schema.model_validate(self._structured.popleft())  # type: ignore[no-any-return]

        return RunnableLambda(_next)

    @property
    def exhausted(self) -> bool:
        return not self._chat and not self._structured and not any(self._by_schema.values())

    @property
    def prompts(self) -> list[list[BaseMessage]]:
        return self._prompts
