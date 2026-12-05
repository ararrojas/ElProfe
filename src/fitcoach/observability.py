"""Tracing (ported from the M7 production API's `app/observability.py`).

- Arize Phoenix (default): when `PHOENIX_COLLECTOR_ENDPOINT` is set, an OTLP tracer
  provider is registered and LangChain/LangGraph are auto-instrumented with OpenInference.
  Every graph node, LLM call (model, tokens → cost) and tool call becomes a span.
- LangSmith (alternative): set `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY`;
  LangChain exports by itself.

`session_context(session_id)` tags every span of a turn with `session.id`, so Phoenix groups
all turns of a conversation in its Sessions view. `root_span` opens one CHAIN span per turn.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any

from fitcoach.config import Settings

log = logging.getLogger(__name__)

_backend: str | None = None


def init_observability(settings: Settings) -> str:
    """Initialise the tracing backend once per process. Returns its name."""
    global _backend
    if _backend is not None:
        return _backend

    endpoint = settings.phoenix_collector_endpoint
    if endpoint:
        from openinference.instrumentation.langchain import LangChainInstrumentor
        from phoenix.otel import register

        if not endpoint.rstrip("/").endswith("/v1/traces"):
            endpoint = endpoint.rstrip("/") + "/v1/traces"
        provider = register(
            project_name=settings.phoenix_project_name,
            endpoint=endpoint,
            batch=True,
            set_global_tracer_provider=True,
            verbose=False,
        )
        LangChainInstrumentor().instrument(tracer_provider=provider)
        _backend = "phoenix"
    elif os.getenv("LANGSMITH_TRACING", "").lower() == "true" and os.getenv("LANGSMITH_API_KEY"):
        _backend = "langsmith"
    else:
        _backend = "none"
    log.info("observability backend: %s (project %s)", _backend, settings.phoenix_project_name)
    return _backend


def backend() -> str:
    return _backend or "none"


@contextmanager
def session_context(session_id: str, **metadata: Any) -> Iterator[None]:
    if _backend == "phoenix":
        from openinference.instrumentation import using_metadata, using_session

        with using_session(session_id), using_metadata({"session_id": session_id, **metadata}):
            yield
    else:
        yield


def _short(value: Any, limit: int = 4000) -> str:
    if isinstance(value, str):
        return value[:limit]
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except TypeError:
        text = str(value)
    return text[:limit]


@asynccontextmanager
async def root_span(name: str, inputs: Any) -> AsyncIterator[dict[str, Any]]:
    """Root CHAIN span for one turn. Put the turn's output in the yielded dict."""
    holder: dict[str, Any] = {}
    if _backend != "phoenix":
        yield holder
        return

    from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode

    tracer = trace.get_tracer("fitcoach")
    with tracer.start_as_current_span(name) as span:
        span.set_attribute(
            SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.CHAIN.value
        )
        span.set_attribute(SpanAttributes.INPUT_VALUE, _short(inputs))
        try:
            yield holder
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)[:200]))
            raise
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, _short(holder.get("output")))
        span.set_status(Status(StatusCode.OK))


def flush() -> None:
    if _backend == "phoenix":
        from opentelemetry import trace

        provider = trace.get_tracer_provider()
        force_flush = getattr(provider, "force_flush", None)
        if callable(force_flush):
            force_flush()
