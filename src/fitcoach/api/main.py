"""FastAPI application: `uvicorn fitcoach.api.main:app`.

The lifespan wires everything once per process: tracing → checkpointer → retriever →
graph → service. Tests call `create_app(service=...)` to inject a graph built with a
scripted LLM and in-memory stores.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from fitcoach import __version__
from fitcoach.api.ratelimit import RateLimiter
from fitcoach.api.schemas import (
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    HealthResponse,
    HistoryResponse,
    PlanResponse,
    ProfileResponse,
    ReadyResponse,
    StreamEvent,
)
from fitcoach.config import Settings, get_settings
from fitcoach.domain import IntakeForm
from fitcoach.graph.builder import build_graph
from fitcoach.graph.checkpointer import open_checkpointer
from fitcoach.llm import get_llm, is_transient_llm_error
from fitcoach.observability import backend, flush, init_observability
from fitcoach.rag.retriever import HybridRetriever, build_client, build_embedder
from fitcoach.service import ChatService

log = logging.getLogger("fitcoach.api")

SessionPath = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class HealthLogFilter(logging.Filter):
    """Keep the Docker healthcheck probes out of the access log."""

    def filter(self, record: logging.LogRecord) -> bool:
        return '"GET /health ' not in record.getMessage()


@asynccontextmanager
async def production_lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s %(message)s")
    logging.getLogger("uvicorn.access").addFilter(HealthLogFilter())
    init_observability(settings)
    async with AsyncExitStack() as stack:
        checkpointer = await stack.enter_async_context(open_checkpointer(settings))
        client = build_client(settings)
        stack.push_async_callback(client.close)
        retriever = HybridRetriever(
            client,
            build_embedder(settings),
            settings.qdrant_collection,
            settings.rag_prefetch_k,
            settings.rag_top_k,
        )
        graph = build_graph(get_llm(), retriever, checkpointer, settings)
        app.state.service = ChatService(graph, settings)
        app.state.retriever = retriever
        app.state.rate_limiter = RateLimiter.from_settings(settings)
        if app.state.rate_limiter:
            stack.push_async_callback(app.state.rate_limiter.close)
        log.info(
            "FitCoach ready (model=%s, checkpointer=%s)", settings.llm_model, settings.checkpointer
        )
        yield
    flush()


def get_service(request: Request) -> ChatService:
    service: ChatService = request.app.state.service
    return service


# Module-level aliases: with `from __future__ import annotations`, FastAPI resolves
# annotations against module globals, so dependency aliases must live here.
Service = Annotated[ChatService, Depends(get_service)]


async def enforce_rate_limit(request: Request, session_id: str) -> None:
    limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter and not await limiter.allow(session_id):
        raise HTTPException(status_code=429, detail="Too many messages, slow down a bit.")


BUSY_DETAIL = "The AI provider is overloaded right now. Please try again in a minute."


def provider_busy(exc: BaseException) -> bool:
    """Still failing after the graph's retries: tell the client to try again later."""
    return is_transient_llm_error(exc)


def sse(stream: AsyncIterator[StreamEvent]) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        try:
            async for event in stream:
                data = event.model_dump_json(include={"data"})
                yield f"event: {event.event}\ndata: {data}\n\n"
        except Exception as exc:  # noqa: BLE001 - report the failure inside the stream
            busy = provider_busy(exc)
            if busy:
                log.warning("LLM provider unavailable: %s", type(exc).__name__)
            else:
                log.exception("stream failed")
            error = ErrorResponse(
                error="llm_unavailable" if busy else type(exc).__name__,
                detail=BUSY_DETAIL if busy else "Something went wrong. Please try again.",
            )
            yield f'event: error\ndata: {{"data": {error.model_dump_json()}}}\n\n'

    return StreamingResponse(events(), media_type="text/event-stream")


def create_app(service: ChatService | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def injected_lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service
        app.state.retriever = None
        app.state.rate_limiter = None
        yield

    app = FastAPI(
        title="FitCoach API",
        version=__version__,
        description=(
            "Multi-agent gym & nutrition assistant: a LangGraph supervisor delegates to a RAG "
            "coach and a deterministic nutrition calculator; conversations persist in Redis."
        ),
        lifespan=injected_lifespan if service else production_lifespan,
        responses={429: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        # No HTTP spans: Phoenix reads a trace's input/output from its root span, which must be
        # the agent turn (`observability.root_span`), not an HTTP wrapper. This also keeps
        # health probes and plain GET reads out of the trace list.
        telemetry={"tracing": False},
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(error="http_error", detail=str(exc.detail)).model_dump(),
        )

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        if provider_busy(exc):
            log.warning("LLM provider unavailable: %s", type(exc).__name__)
            return JSONResponse(
                status_code=503,
                content=ErrorResponse(error="llm_unavailable", detail=BUSY_DETAIL).model_dump(),
            )
        log.exception("unhandled error")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(error=type(exc).__name__, detail="Internal error").model_dump(),
        )

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health() -> HealthResponse:
        return HealthResponse()

    @app.get("/ready", response_model=ReadyResponse, tags=["ops"])
    async def ready(request: Request) -> ReadyResponse:
        checks: dict[str, bool] = {"graph": request.app.state.service is not None}
        retriever: HybridRetriever | None = request.app.state.retriever
        if retriever is not None:
            try:
                checks["knowledge_base"] = await retriever.is_ready()
            except Exception:  # noqa: BLE001
                checks["knowledge_base"] = False
        return ReadyResponse(
            status="ready" if all(checks.values()) else "degraded",
            checks=checks,
            llm_model=settings.llm_model,
            tracing=backend(),
        )

    @app.post(
        "/v1/chat",
        response_model=ChatResponse,
        tags=["chat"],
    )
    async def chat(body: ChatRequest, service: Service, request: Request) -> ChatResponse:
        await enforce_rate_limit(request, body.session_id)
        return await service.chat(body.session_id, body.message)

    @app.post(
        "/v1/chat/stream",
        tags=["chat"],
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    async def chat_stream(
        body: ChatRequest, service: Service, request: Request
    ) -> StreamingResponse:
        await enforce_rate_limit(request, body.session_id)

        return sse(service.stream(body.session_id, body.message))

    @app.post("/v1/sessions/{session_id}/plan", response_model=ChatResponse, tags=["plan"])
    async def build_plan(
        session_id: SessionPath, intake: IntakeForm, service: Service, request: Request
    ) -> ChatResponse:
        """Submit the intake survey: builds (or rebuilds) the personalised plan."""
        await enforce_rate_limit(request, session_id)
        return await service.build_plan(session_id, intake)

    @app.post(
        "/v1/sessions/{session_id}/plan/stream",
        tags=["plan"],
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    async def build_plan_stream(
        session_id: SessionPath, intake: IntakeForm, service: Service, request: Request
    ) -> StreamingResponse:
        await enforce_rate_limit(request, session_id)
        return sse(service.stream_plan(session_id, intake))

    @app.get("/v1/sessions/{session_id}/plan", response_model=PlanResponse, tags=["plan"])
    async def get_plan(session_id: SessionPath, service: Service) -> PlanResponse:
        return await service.plan(session_id)

    @app.get("/v1/sessions/{session_id}/history", response_model=HistoryResponse, tags=["sessions"])
    async def history(session_id: SessionPath, service: Service) -> HistoryResponse:
        return await service.history(session_id)

    @app.get("/v1/sessions/{session_id}/profile", response_model=ProfileResponse, tags=["sessions"])
    async def profile(session_id: SessionPath, service: Service) -> ProfileResponse:
        return await service.profile(session_id)

    @app.delete("/v1/sessions/{session_id}", status_code=204, tags=["sessions"])
    async def delete_session(session_id: SessionPath, service: Service) -> None:
        await service.delete(session_id)

    return app


app = create_app()
