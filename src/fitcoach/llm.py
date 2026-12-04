"""Chat-model factory (ported from the M6 orchestrator's `llm.py`).

The provider is chosen with `LLM_MODEL` ("provider:model", any `init_chat_model` id), so
swapping Gemini ↔ Claude ↔ OpenAI is a config change, never a code change. Every call
site uses the async API (`ainvoke` / `astream`).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, cast

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.rate_limiters import InMemoryRateLimiter

from fitcoach.config import get_settings


@lru_cache(maxsize=4)
def get_llm(model: str | None = None) -> BaseChatModel:
    settings = get_settings()
    kwargs: dict[str, Any] = {
        "temperature": settings.llm_temperature,
        "timeout": settings.llm_timeout_s,
        "max_retries": settings.llm_max_retries,
    }
    if settings.llm_rpm > 0:
        kwargs["rate_limiter"] = InMemoryRateLimiter(
            requests_per_second=settings.llm_rpm / 60, check_every_n_seconds=0.2
        )
    return cast(BaseChatModel, init_chat_model(model or settings.llm_model, **kwargs))


TRANSIENT_STATUS = (429, 500, 502, 503, 504, 529)


def is_transient_llm_error(exc: BaseException) -> bool:
    """Overload / rate-limit errors from any provider SDK, wrapped or not.

    Streaming calls are not retried by every SDK (Gemini raises a 503 mid-stream), so the
    graph retries the node instead (see `RetryPolicy` in the graph builder).
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = getattr(current, "code", None) or getattr(current, "status_code", None)
        if status in TRANSIENT_STATUS:
            return True
        text = str(current)[:80]
        if any(f"{code} " in text for code in ("429", "503", "529")):
            return True
        current = current.__cause__ or current.__context__
    return False


def message_text(message: BaseMessage | str) -> str:
    """Plain text of a message: content can be a string or a list of blocks."""
    content: Any = message if isinstance(message, str) else message.content
    if isinstance(content, str):
        return content.strip()
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts).strip()
