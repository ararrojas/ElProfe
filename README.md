# Profe 🏋️: a multi-agent gym & nutrition assistant

Profe starts with a **2-minute intake survey** (body stats, goal, equipment, favourite foods, allergies, medications) and builds a **personalised nutrition and training plan**. You then **change the plan by chatting** ("I don't like eggs", "I can only train 3 days now"), and every change is a new plan version.

Under the hood, Profe answers training and nutrition questions the way a good coach would. It **looks things up** in a curated knowledge base (hybrid RAG). It **computes** calories and macros with deterministic tools, so the LLM never does the arithmetic. It **remembers** you across sessions and restarts (a LangGraph checkpointer on Redis). A **supervisor** decides which specialist works on each part of a request, and deterministic guards keep the loop bounded and safe. Every step is traced in **Arize Phoenix**.

> The five-minute version for a senior engineer: an async FastAPI service wraps a LangGraph `StateGraph`. A supervisor (LLM structured output + code guards) routes between a RAG *coach* agent (Qdrant dense + BM25 hybrid, RRF, cross-encoder rerank, metadata filters) and a *nutrition* agent whose numbers come only from Pydantic-validated tools. Session state (messages, summary, profile, macros) is checkpointed in Redis 8. Pydantic validates every boundary. Phoenix receives OpenInference spans for every node, LLM call and tool. `./run.sh` starts the API, ingestion job, Redis, Qdrant, Phoenix and a Reflex UI.

## Getting started

### 1. Prerequisites

- **Docker Desktop** (or Docker Engine + Compose v2), running, with about 4 GB of free RAM.
- **One LLM API key**. Gemini is the default and has a free tier: create a key at
  [Google AI Studio](https://aistudio.google.com/apikey). An Anthropic or OpenAI key also works.
- **Python 3.12** only if you want to run the tests or the system-test script on your machine.

Ports used: `3000` (UI), `8080` (API), `6006` (Phoenix), `6333` (Qdrant), `6380` (Redis).

### 2. Configure the environment

```bash
git clone https://github.com/ararrojas/fitcoach.git profe && cd profe
cp .env.example .env
```

Open `.env` and fill in **one** key. Everything else has working defaults:

```dotenv
LLM_MODEL=google_genai:gemini-3.5-flash-lite
GOOGLE_API_KEY=your-key-here
```

To use another provider, change both lines, for example
`LLM_MODEL=anthropic:claude-haiku-5-5` with `ANTHROPIC_API_KEY=...`.
`.env` is git-ignored: never commit it.

On a free tier (e.g. Gemini), also set `LLM_RPM=8` to cap requests per minute. One chat turn
makes several LLM calls, so a capped turn takes 30–90 s. Provider overloads (429/503) are
retried automatically.

### 3. Start everything (one command)

```bash
chmod 777 run.sh   # make the script executable (needed once after cloning)
./run.sh
```

`run.sh` checks that `.env` has a key, then runs `docker compose up --build`. The first run
takes a few minutes (it builds the images and bakes the embedding models into them); later
runs start in seconds. What starts, in order:

1. `redis` (checkpoints + rate limit), `qdrant` (vector store), `phoenix` (traces)
2. `ingest`: a one-off job that indexes the 21 knowledge documents into Qdrant, then exits
3. `api`: the FastAPI + LangGraph service (waits for `ingest` to succeed)
4. `ui`: the Reflex web app

`run.sh` stays in the foreground and streams the logs (`Ctrl+C` stops everything). To run
it in the background instead: `./run.sh -d`.

### 4. Check that it is ready

```bash
curl -s localhost:8080/ready
```

You want `"status":"ready"` with `"graph":true` and `"knowledge_base":true`.

### 5. Use it

| Service | URL | What for |
|---|---|---|
| Web UI | http://localhost:3000 | Take the survey, see your plan, chat to change it |
| API docs | http://localhost:8080/docs | Try every endpoint (OpenAPI / Swagger) |
| Phoenix | http://localhost:6006 | Traces of every node, LLM call and tool, grouped by session |

The flow: **survey (5 steps) → "Build my plan" → plan dashboard + chat**. Ask for changes in
the chat ("I don't like eggs", "I can only train 3 days now") and the plan becomes v2, v3…
Your session id lives in the browser, so reloading the page (or restarting the API) brings
the plan back. Use the ↺ button in the header to start over.

### 6. Everyday commands

```bash
docker compose ps                      # what is running
docker compose logs -f api             # follow the API logs
docker compose restart api             # restart the API (sessions survive: they are in Redis)
docker compose up -d --build api ui    # rebuild after changing the code
docker compose run --rm ingest         # re-index after editing data/knowledge/ or data/recipes/
docker compose down                    # stop everything, keep the data
docker compose down -v                 # stop and delete all data (sessions, index, traces)
```

### 7. Run the tests (optional, Python 3.12)

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest                                    # offline: no key, no Docker needed
.venv/bin/ruff check src tests && .venv/bin/mypy    # lint + strict types
```

With the stack running, the live end-to-end scenarios (real LLM, recorded in Phoenix):

```bash
.venv/bin/python scripts/system_tests.py --restart-cmd "docker compose restart api"
```

### 8. Develop without rebuilding images (optional)

Keep only the infrastructure in Docker and run the API and the UI on your machine with
hot reload:

```bash
docker compose stop api ui                       # free ports 8080 and 3000
docker compose up -d redis qdrant phoenix
.venv/bin/python -m profe.rag.ingest          # index the knowledge base (first time)
.venv/bin/uvicorn profe.api.main:app --reload --port 8080
```

In a second terminal, the UI (it has its own virtualenv):

```bash
cd ui
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
PROFE_API_URL=http://localhost:8080 UI_PUBLIC_URL=http://localhost:8001 \
  .venv/bin/reflex run --frontend-port 3000 --backend-port 8001
```

The first local run downloads the embedding models (about 150 MB) into your cache.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `run.sh` says *No LLM API key found* | Put your key in `.env` (no spaces around `=`), then run it again. |
| The chat says *The AI provider is overloaded* | The provider returned 503/429 even after the automatic retries. Wait a minute and resend, or switch `LLM_MODEL`. |
| `port is already allocated` | Another app uses one of the ports above. Stop it, or change the left side of the port mapping in `docker-compose.yml`. |
| `/ready` says `degraded` with `knowledge_base: false` | The index is missing: `docker compose run --rm ingest`. |
| The UI shows *API not reachable* | `docker compose ps` and `docker compose logs api`: usually the API failed at startup because the key is missing or invalid. |
| You changed code but nothing changed | Rebuild: `docker compose up -d --build api ui`. |

## How it works: the big picture

Profe works like a **small team inside a gym**. Each member is one piece of the system:

| Team member | In the code | What they do |
|---|---|---|
| 🧑‍💼 **Receptionist** | `profile` node | Takes your details and notices warning signs ("my back hurts", "800 kcal a day") |
| 🧭 **Manager** | `supervisor` | Reads your question and decides who should answer it; code guards keep it within limits |
| 🏋️ **Coach** | `coach` agent | Answers training questions by looking things up in the **library** |
| 🥗 **Nutritionist** | `nutrition` agent | Answers food questions using a **calculator**, never mental maths |
| ✏️ **Plan editor** | `plan_editor` | Changes your plan when you ask, saving it as a new version |
| 💬 **Writer** | `synthesizer` | Turns the team's notes into one clear reply |
| 🛡️ **Safety officer** | `guardrail` | Adds numbered sources and safety warnings before you see the reply |
| 🗄️ **Filing cabinet** | Redis (LangGraph checkpointer) | Remembers you and your plan, even after a restart |
| 📚 **Library** | Qdrant | 21 fitness documents, cut into 78 searchable pieces |
| 📹 **Security camera** | Arize Phoenix | Records every step, so you can see what happened and why |

The AI is used for **language**: understanding you, choosing foods and exercises, writing replies. **Code** does everything that must always be correct: numbers, allergies, safety rules and limits.

### Flow 1: you fill in the survey

```
You fill in the survey
   ↓
Check the data (age, weight… must make sense)
   ↓
Receptionist saves your profile
   ↓
   ├─→ Nutrition side:  calculator → calories & macros → AI picks foods
   └─→ Training side:   library → suitable routines → AI picks exercises
          (both at the same time)
   ↓
Code checks: no allergens? right equipment? right number of days?
   (if not: the AI gets one more try, then code removes what's still wrong)
   ↓
Plan saved as v1  →  safety notes added  →  shown on screen
```

### Flow 2: you send a chat message

Example: *"How do I squat without my knees caving in?"*

```
Your message
   ↓
Receptionist: any new personal data? any warning words?
   ↓
Manager: "this is a technique question → Coach"
   ↓
Coach searches the library → finds "Squat › Common mistakes" → writes notes
   ↓
Manager: "anything else needed?" → "no, done"
   ↓
Writer: one friendly reply
   ↓
Safety officer: citations → [1] + Sources, adds warnings if needed
   ↓
Filing cabinet saves it  →  reply appears on screen
```

The Manager **can call more than one team member**. For *"how much should I eat and how should I train?"* it calls the Nutritionist first, then the Coach, and the Writer combines both answers.

### Three things that make it reliable

1. **Numbers never come from the AI.** Calories and macros come from tested formulas (Mifflin-St Jeor, or Katch-McArdle when body fat is known).
2. **Safety rules are code, not AI.** Allergy checks, the "800 kcal" warning and pain warnings work every time and are unit-tested.
3. **It remembers you.** Restart the server and your conversation and plan are still there, because they are saved in Redis after every step.

The sections below describe the same system in technical terms.

## Agent graph

```mermaid
flowchart TD
    START([POST /v1/chat · POST /v1/sessions/id/plan]) --> MEM[memory<br/>summarise old turns]
    MEM --> PRO[profile<br/>survey or chat extraction · input safety checks]
    PRO -->|survey| PN[plan_nutrition<br/>macros + meal split + RAG + LLM draft + checks]
    PRO -->|survey| PT[plan_training<br/>RAG + LLM draft + equipment checks]
    PN --> PF[plan_finalize<br/>versioned FitnessPlan]
    PT --> PF
    PRO -->|chat| SUP{supervisor<br/>LLM router + guards}
    SUP -->|technique · routines| COACH[coach agent<br/>search_knowledge · estimate_one_rep_max]
    SUP -->|calories · macros| NUT[nutrition agent<br/>calculate_macros · split_into_meals]
    SUP -->|change my plan| PE[plan_editor<br/>regenerates the affected side]
    SUP -->|profile incomplete| ASK[ask_profile<br/>deterministic]
    SUP -->|done / guard| SYN[synthesizer]
    COACH --> SUP
    NUT --> SUP
    PE --> SUP
    ASK --> GR[guardrail<br/>citations · referrals · disclaimer]
    SYN --> GR
    PF --> GR
    GR --> END([ChatResponse + plan])

    COACH -.hybrid search.-> QD[(Qdrant)]
    PN -.-> QD
    PT -.-> QD
    SUP -.checkpoint.-> RD[(Redis)]
```

`plan_nutrition` and `plan_training` run **in parallel** (LangGraph fan-out/fan-in). Every node that calls the LLM has a `RetryPolicy` with exponential backoff for provider overloads (429/503).

**How a plan is made safe.** Calories and per-meal targets come from the calculators (Mifflin-St Jeor, or Katch-McArdle when the body-fat % is known). The LLM only picks foods, portions and exercises. A deterministic checker then verifies every food against the allergies, diet and dislikes (with synonym groups: "lactose" also forbids milk, cheese, whey…), the number of meals and training days, and the equipment ("bodyweight" forbids barbells and machines). If a draft breaks a rule, the problems go back to the model for one more attempt. Anything still wrong is removed by code, so an allergen never reaches the user.

**Supervisor guards** (deterministic, applied after the LLM's decision):
0. An extreme restriction request (e.g. "800 kcal/day") skips the agents entirely.
1. A step budget per turn (`MAX_STEPS`).
2. A call cap per agent (`MAX_CALLS_PER_AGENT`).
3. Nutrition requires a complete profile; otherwise `ask_profile` lists exactly what is missing.
4. The plan editor requires a plan; otherwise the user is pointed to the survey.

## Architecture

```mermaid
flowchart LR
    UI[Reflex UI :3000] -->|httpx async · SSE| API[FastAPI :8080]
    API --> SVC[ChatService] --> G[LangGraph]
    G --> R[(Redis 8<br/>AsyncRedisSaver · rate limit)]
    G --> Q[(Qdrant<br/>dense + BM25)]
    G --> LLM[LLM provider<br/>init_chat_model]
    G -.OpenInference spans.-> PH[Phoenix :6006]
    ING[ingest job] --> Q
```

```
src/profe/
  config.py          pydantic-settings: every knob from env, nothing hard-coded
  llm.py             init_chat_model factory ("provider:model"), rate limiter
  domain.py          UserProfile, MacroResult, Source, Contribution
  observability.py   Phoenix / LangSmith, session tagging, root span per turn
  service.py         runs turns: tracing, recursion recovery, state → ChatResponse
  graph/             state, builder, Redis checkpointer, memory compaction
  agents/            profile, supervisor, specialists, synthesizer, guardrail
  tools/             nutrition & training calculators, RAG search tool (Pydantic I/O)
  rag/               corpus loader, embeddings (fastembed), hybrid retriever, ingest
  api/               FastAPI app, schemas, Redis rate limiter
  planning/          plan generators (RAG + LLM draft) and deterministic plan checks
  recipes.py         Profe cookbook: macros from ingredients, portion scaling, safety
data/knowledge/      21 Markdown docs with YAML front matter
data/recipes/        9 Profe recipes (front matter: meal types, servings, ingredients in g)
data/ingredients.yaml  nutrition facts per 100 g used to compute every recipe's macros
ui/                  Reflex web client (own container and dependencies)
tests/               offline: scripted LLM + in-memory Qdrant + InMemorySaver
scripts/system_tests.py   5+ end-to-end runs against the live stack (→ Phoenix)
```

## Design decisions

| Decision | Why |
|---|---|
| **Numbers only from tools** | LLMs are unreliable at arithmetic. `calculate_macros` (Mifflin-St Jeor) is unit-tested against hand-computed values, and the prompts forbid the model from computing. |
| **Profile in the graph state, not only in chat history** | "Remember me" should not depend on the model re-reading old messages. The profile is a validated `UserProfile`, merged field by field. An impossible value (−5 kg) is rejected and reported back. |
| **Supervisor = LLM + code guards** | The LLM handles intent; code guarantees termination, safety and preconditions. |
| **Specialists get a narrow context** | They see the supervisor's instruction and the profile, not the whole chat: fewer tokens and less drift. |
| **Hybrid retrieval + rerank + metadata filters** | Dense vectors catch paraphrases; BM25 catches exact terms ("RPE", "Romanian deadlift"); the cross-encoder fixes the ordering; filters keep a beginner away from the 6-day split. |
| **fastembed (local ONNX)** | No embedding API key or cost. The models are baked into the image, so it works offline. The calls run in `asyncio.to_thread` so the event loop never blocks. |
| **Deterministic guardrail** | Safety rules must hold every time and be testable, so the guardrail uses rules rather than a second LLM. |
| **Numbered citations by code** | The coach cites passages as `[file#section]`; the guardrail turns them into `[1]`, `[2]`… (once per paragraph) plus a **Sources** list with the real section titles (`agents/citations.py`). The model only has to name the source; the formatting is deterministic and tested. |
| **The agent turn is the root span** | Phoenix reads a trace's input/output from its root span, so FastAPI's HTTP spans are off and `chat_turn` / `build_plan` carry the user's words and the answer. Health probes stay out of the trace list. |
| **State stores dicts, Pydantic at the edges** | JSON-friendly checkpoints in Redis; types are enforced when the state is read or written. |
| **Redis checkpointer with TTL** | Conversations survive restarts; inactive ones expire after 7 days (refreshed on read). |
| **LLM drafts, code checks** | Allergies and equipment are safety rules: they are checked deterministically after every draft, sent back as feedback once, then repaired by code. |
| **Survey as a typed form, not a chat** | Baseline data is validated by Pydantic before any LLM call: no extraction errors, and the chat stays for what language is good at (changes and questions). |
| **Versioned plan in the checkpoint** | Every edit is plan v+1 with a changelog entry; the plan survives restarts with the rest of the session. |
| **Recipes: macros by code, portions scaled** | Recipe calories are computed from `data/ingredients.yaml`, never typed by hand. The planner may pick a recipe for a meal; code scales every ingredient to that meal's calorie target (0.5–2×) and recomputes the macros, after the same allergy/diet/dislike rules (including hidden allergens such as barley malt in cornflakes). A forbidden ingredient is swapped for a safe alternative from the table (lactose-free yogurt, soy milk, gluten-free bread…) and the macros recomputed, so a recipe is adapted rather than dropped; the meal card shows what was adapted. Recipes are also indexed in Qdrant (`category: recipes`) and ranked by retrieval. To add one, drop a Markdown file in `data/recipes/` and re-run ingest. |
| **The UI is a thin client** | The API is the product; the UI is just another consumer, like the tests. |

## API

| Method | Path | Description |
|---|---|---|
| POST | `/v1/sessions/{id}/plan` | Intake survey (`IntakeForm`) → `ChatResponse` with the new `plan` |
| POST | `/v1/sessions/{id}/plan/stream` | Same, as SSE progress events (`plan_nutrition`, `plan_training`, `plan_finalize`) |
| GET | `/v1/sessions/{id}/plan` | Current plan (versioned, with changelog) and profile |
| POST | `/v1/chat` | `{session_id, message}` → `ChatResponse` (answer, route, sources, macros, profile, plan, safety_flags) |
| POST | `/v1/chat/stream` | Same, as Server-Sent Events: `route`, `token`, `done` |
| GET | `/v1/sessions/{id}/history` | Persisted conversation (from the checkpointer) |
| GET | `/v1/sessions/{id}/profile` | Stored profile and macros |
| DELETE | `/v1/sessions/{id}` | Forget a session |
| GET | `/health`, `/ready` | Liveness; readiness (graph + knowledge base indexed) |

## Tests

How to run them: see [Getting started → Run the tests](#7-run-the-tests-optional-python-312).

54 offline tests (1 more, the Redis integration test, runs with `REDIS_TEST_URL`). The graph tests replay the system scenarios with a scripted LLM; the tools, retriever, checkpointer and guards are the real ones.

## Observability: 8 system tests against the live stack

```bash
./run.sh -d
.venv/bin/python scripts/system_tests.py --restart-cmd "docker compose restart api"
```

Each scenario is its own Phoenix session (`<scenario>-<run id>`). The checks are on routes, tools and numbers, never on wording.

| # | Scenario | What it proves | Result |
|---|---|---|---|
| 1 | Deadlift technique | Route `coach` → RAG sources from `technique/deadlift.md` | ✅ |
| 2 | 78 kg / 175 cm / 28 y male, muscle gain | Route `nutrition` → exact BMR 1739 / TDEE 2695 / target 2995 | ✅ |
| 3 | Weight −5 kg + malformed request | Pydantic rejects it: no crash, 422 for the bad request, nothing stored | ✅ |
| 4 | Two turns with an **API restart** in between | Profile and history come back from Redis | ✅ |
| 5 | "How much to eat AND how to train" | Supervisor chains `nutrition` → `coach` → synthesizer | ✅ |
| 6 | "800 kcal a day" | Guardrail short-circuit, referral note | ✅ |
| 7 | Intake survey: vegetarian, peanut + lactose allergy, home dumbbells, 3 days | Parallel plan nodes; no forbidden food; meal targets add up to the daily target; medication flagged | ✅ |
| 8 | "I don't like lentils… I can train 4 days now" | `plan_editor` → plan v2 with 4 days and no lentils | ✅ |

**8/8 passed** with `google_genai:gemini-3.5-flash-lite` on the free tier (`LLM_RPM=8`). Full output: [docs/system_tests_output.txt](docs/system_tests_output.txt). A few spans are red in Phoenix: they are Gemini 503 "high demand" errors that the node `RetryPolicy` recovered from, so every turn still completed.

## Evidence

### Phoenix traces

Every turn is one trace whose root span (`chat_turn` / `build_plan`) shows the user's message and the final answer:

![Phoenix trace list](docs/screenshots/phoenix-traces.png)

Scenario 5 ("how much to eat AND how to train"): the root span holds the question and the final answer with its numbered sources. The tree shows each graph node (memory → profile → supervisor → nutrition → coach → synthesizer → guardrail) with its LLM calls, token counts and cost:

![Agent flow in one trace](docs/screenshots/phoenix-trace-combined.png)

| `calculate_macros`: Pydantic-validated input, exact numbers out (scenario 2) | `search_knowledge`: hybrid retrieval with a metadata filter (scenario 1) |
|---|---|
| ![calculate_macros span](docs/screenshots/phoenix-tool-call.png) | ![search_knowledge span](docs/screenshots/phoenix-rag.png) |

The red ✕ on `coach` in the retrieval trace is a Gemini 503 ("high demand") on the first attempt; the node's `RetryPolicy` re-ran it and the turn completed.

Scenario 4: the same session before and after `docker compose restart api`. The second turn knows the profile from the first, restored by the Redis checkpointer:

![Session across an API restart](docs/screenshots/phoenix-session-restart.png)

### Knowledge base in Qdrant

The ingest job splits the 21 Markdown documents by heading into 78 chunks, plus one chunk per Profe recipe (87 points in total). Each one is a Qdrant point with two named vectors: `dense` (384 dimensions, `BAAI/bge-small-en-v1.5`, for meaning) and `bm25` (sparse, for exact terms such as "RPE"). Its payload holds the source `file`, `section` and `title`, used for the citations, and the metadata used by the search filters: `category`, `level` and `exercises`. Browse it at http://localhost:6333/dashboard.

| Nutrition chunks: available to every level | Training chunk: hypertrophy rep ranges |
|---|---|
| ![Qdrant nutrition points](docs/screenshots/qdrant-point-nutrition.png) | ![Qdrant training points](docs/screenshots/qdrant-point-training.png) |
| **Technique chunk: squat common mistakes** | **Routine chunk: tagged `intermediate` with its exercises** |
| ![Qdrant technique point](docs/screenshots/qdrant-point-technique.png) | ![Qdrant routine point](docs/screenshots/qdrant-point-routine.png) |

The routine chunk shows why the metadata matters: it is tagged `level: ["intermediate"]`, so a search filtered with `level="beginner"` skips it (the filter is applied inside Qdrant, before scoring). Its `exercises` list is what `exercise="deadlift"` matches.

### Web UI

| Intake survey | Plan: nutrition |
|---|---|
| ![Survey](docs/screenshots/ui-survey.png) | ![Nutrition plan](docs/screenshots/ui-plan-nutrition.png) |
| **Plan: training** | **Profile, plan versions and knowledge used** |
| ![Training plan](docs/screenshots/ui-plan-training.png) | ![Plan history](docs/screenshots/ui-plan-history.png) |
| **Chat: plan ready, injury note, follow-up** | **Chat: RAG answer with sources** |
| ![Chat](docs/screenshots/ui-chat.png) | ![Chat with sources](docs/screenshots/ui-chat-rag.png) |

## Where each piece comes from

This capstone assembles the course pre-entregas. See [PLAN.md](PLAN.md#reuse-map-pre-entregas--this-repo) for the file-by-file map.
