# FitCoach: implementation plan

The final project for the AI Engineering course (Module 8): a production-grade "Intelligence System" that combines RAG, a supervisor with agents, a professional API and full tracing. It is built by assembling and refactoring the Module 5–7 pre-entregas.

## Rubric → where it is covered

| Weight | Criterion | Where |
|---|---|---|
| 30% | Architecture & coherence | `src/fitcoach/` layers: `agents/`, `graph/`, `rag/`, `tools/`, `api/`, `observability.py`, `config.py`; README diagram |
| 25% | Robustness: async + Pydantic | Every node, tool and client is `async`. CPU-bound embeddings run in `asyncio.to_thread`. Pydantic sits at the API, the tools, the structured outputs and the state boundaries |
| 20% | Persistence & observability | `AsyncRedisSaver` (`graph/checkpointer.py`); Phoenix + OpenInference (`observability.py`); 5+ system runs (`scripts/system_tests.py`) |
| 15% | Docs & deployment | `README.md` with the Mermaid graph; `docker compose up` / `./run.sh` |
| 10% | Environment & standards | Python 3.12, pinned `pyproject.toml`, `.env.example`, ruff + mypy strict |

## Reuse map (pre-entregas → this repo)

| Origin | Piece | Destination |
|---|---|---|
| M6/M7 orchestrator | Supervisor with structured-output routing + deterministic guards | `agents/supervisor.py` (now async, English, gym domain, +safety and profile guards) |
| M6/M7 orchestrator | Specialists with narrow context | `agents/specialist.py`, `agents/specialists.py` |
| M6/M7 orchestrator | Synthesizer | `agents/synthesizer.py` |
| M6/M7 orchestrator | Phoenix/LangSmith observability, session tagging, root span | `observability.py` |
| M6/M7 orchestrator | `AsyncRedisSaver` with TTL, Redis 8 + Phoenix compose | `graph/checkpointer.py`, `docker-compose.yml` |
| M6/M7 orchestrator | `init_chat_model` LLM factory with rate limiter | `llm.py` |
| M6/M7 orchestrator | Scripted fake LLM for offline tests | `tests/fakes.py` |
| M5 library agent | Summary compaction that never splits tool call/result | `graph/memory.py` |
| M5 library agent | Recursion-limit recovery | `service.py::_close_cut_turn` |
| M5 library agent | Tool errors returned as data | `agents/specialist.py::execute_tool` |
| M5 library agent | pyproject + ruff + mypy strict + pytest-asyncio config | `pyproject.toml` |

**Fixed while porting:** sync `invoke` calls inside nodes, the TF-IDF-over-JSON "RAG", the deprecated `create_react_agent`, untyped `dict` responses, unpinned dependencies, scattered `os.getenv` calls, and routing on Spanish regexes.
**Dropped:** the Redis job queue/worker (an interactive chat fits `POST /chat` + SSE better). HITL `interrupt` is a stretch goal.

## Phases

- [x] **1. Scaffold**: pyproject, settings, compose, Dockerfile, run.sh, `.env.example`
- [x] **2. Tools**: macro calculator, meal split, 1RM; Pydantic I/O; unit tests with hand-checked numbers
- [x] **3. RAG**: 17 Markdown docs with front matter; header-aware chunking; Qdrant hybrid (dense + BM25, RRF) + cross-encoder rerank + metadata filters; ingest job
- [x] **4. Graph**: memory → profile → supervisor ⇄ {coach, nutrition} → synthesizer / ask_profile → guardrail
- [x] **5. API**: `/v1/chat`, `/v1/chat/stream` (SSE), history, profile, delete, `/health`, `/ready`, Redis rate limit
- [x] **6. Reflex UI**: chat with streaming, profile/macros sidebar, route badges, sources, Phoenix link
- [x] **6b. Intake survey → personalised plan → edit by chat**: `IntakeForm` (sex, body stats, body fat, activity, experience, days, gym/home/bodyweight, goal incl. recomp, diet, meals, favourite/disliked foods, allergies, medications, injuries); parallel `plan_nutrition` + `plan_training` nodes; deterministic allergy/diet/equipment checks with one feedback retry and a final repair; versioned `FitnessPlan`; `plan_editor` agent; Katch-McArdle when body fat is known; redesigned Reflex UI (survey wizard, plan dashboard, chat side panel)
- [x] **6c. Robustness found in the live run**: LangGraph `RetryPolicy` on every LLM node for 429/503 (Gemini streams fail without SDK retries); 503 `llm_unavailable` instead of 500; failed turns are rolled back (no unanswered message left in history)
- [x] **6d. FitCoach cookbook**: 9 own recipes in `data/recipes/`, macros computed from `data/ingredients.yaml`, indexed in Qdrant (`category: recipes`); the meal planner can use a recipe for a meal, scaled by code to the meal's kcal target after the safety rules; recipe card with steps in the UI
- [x] **7. Live run with a real LLM key**: Gemini free tier (`LLM_RPM=8`); 8/8 system tests pass. Fixed: numbered citations instead of raw `[file#section]` tags; agent turn as the Phoenix root span (input/output visible, no health-probe noise); Phoenix healthcheck so no spans are lost at startup
- [x] **8. Evidence**: Phoenix and UI screenshots in `docs/screenshots/`, test output in `docs/system_tests_output.txt`, README "Evidence" section
- [ ] **9. Final checks**: clean clone + `./run.sh` on a fresh machine, no secrets in git history, README polish

## Open questions / next iterations

- Optional: an HITL approval when the guardrail fires (reuse `interrupt()` from M7).
- Optional: a weekly check-in (new weight → plan v+1) and a shopping list generated from the meals.
- Optional: a fallback model when the primary provider is overloaded.
- Optional: a Phoenix evals notebook (retrieval relevance / hallucination) as a bonus.
