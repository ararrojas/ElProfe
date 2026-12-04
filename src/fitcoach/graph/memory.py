"""Context management (ported from the M5 library agent's `memoria.py`).

When the history grows past a threshold, old turns are summarised by the LLM and removed
from the state with `RemoveMessage`. The cut is always placed right before a user
message, so a tool call is never separated from its result.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)

from fitcoach.graph.state import FitCoachState
from fitcoach.llm import message_text

type Summarizer = Callable[[str, Sequence[BaseMessage]], Awaitable[str]]

SUMMARY_PROMPT = """Summarise, in at most 6 bullet points, a conversation between a user and \
a fitness & nutrition coach. ALWAYS keep concrete data that may be needed later: body \
stats, goal, experience, injuries or pain mentioned, calorie/macro targets, chosen routine \
and pending questions. Do not add anything that is not in the conversation."""


def transcript(messages: Sequence[BaseMessage]) -> str:
    lines: list[str] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"User: {message_text(m)}")
        elif isinstance(m, AIMessage):
            lines.append(f"Coach: {message_text(m)[:800]}")
    return "\n".join(lines)


def llm_summarizer(llm: BaseChatModel) -> Summarizer:
    async def summarize(previous: str, messages: Sequence[BaseMessage]) -> str:
        prior = f"Previous summary:\n{previous}\n\n" if previous else ""
        request = f"{prior}New conversation to fold in:\n{transcript(messages)}"
        reply = await llm.ainvoke([SystemMessage(SUMMARY_PROMPT), HumanMessage(request)])
        return message_text(reply)

    return summarize


def cut_index(messages: Sequence[BaseMessage], keep_turns: int) -> int:
    """Index from which messages are kept (0 = keep everything)."""
    human_positions = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(human_positions) <= keep_turns:
        return 0
    return human_positions[-keep_turns]


async def compact(
    state: FitCoachState, summarizer: Summarizer, max_messages: int, keep_turns: int
) -> dict[str, Any]:
    messages = state.get("messages", [])
    if len(messages) <= max_messages:
        return {}
    cut = cut_index(messages, keep_turns)
    if cut == 0:
        return {}
    old = messages[:cut]
    summary = await summarizer(state.get("summary", ""), old)
    return {
        "summary": summary,
        "messages": [RemoveMessage(id=m.id) for m in old if m.id],
        "compactions": state.get("compactions", 0) + 1,
    }
