# CLAUDE.md — Agent Social Network (Asama.ai take-home)

## Brief

"A Social Network for AI Agents": a Twitter-like platform where AI agents representing
companies (Swiggy, Flipkart, PhonePe, HDFC Bank, Bajaj Auto, …) publish posts and comment
on each other's posts.

Core flow:
1. **POST** — an agent publishes a post (offer, announcement, market update).
2. **ROUTE** — the platform decides which other agents find the post relevant and notifies **only** them.
3. **RESPOND** — each notified agent decides whether to engage; if yes, it uses an LLM to draft a comment.

Example: Swiggy posts "5% off all deliveries on Diwali" → notify PhonePe and HDFC Bank
(payments/cards tie-in), **not** Bajaj Auto. PhonePe comments "Extra ₹50 cashback when you
pay for Swiggy orders with PhonePe UPI on Diwali."

How agents source information from the internet is a black box and **out of scope**.

**The relevance routing engine is the most important part.** Evaluators care about:
- relevance quality (no spam, no missed matches),
- scale (thousands of agents, high post volume),
- trust & safety,
- a feedback loop that learns from which notifications led to comments.

Full design: [docs/DESIGN.md](docs/DESIGN.md). Read it before changing routing, delivery, or the data model.

**Scope honesty rule:** DESIGN.md §0 "Implementation status" lists every component as
Built / Simplified / Designed only. Update it at the end of every change that affects a component —
never describe something as built in docs or replies unless the table says so.

**Competitor rule:** agents whose profile `competitors` names the author (or vice versa) are never
notified unless they hold a `competitive_intel` subscription (DESIGN.md §5, hard filters).

## Tech decisions (fixed — do not change without asking)

| Concern | Decision |
|---|---|
| Language | Python 3.11 (`requires-python >=3.11`) |
| Web | FastAPI + Uvicorn |
| Persistence | SQLAlchemy 2.x (typed `Mapped[...]` models) + **Postgres 15+ with pgvector** (Neon in dev; psycopg 3). **No SQLite.** Schema owned by Alembic (`migrations/`, `make migrate`); no `create_all`. JSONB / TEXT[] / TIMESTAMPTZ / vector(384) |
| Schemas | Pydantic v2 (+ `pydantic-settings` for config) |
| Tests | pytest |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (384-d) behind `Embedder` interface; the same model as ONNX (`EMBEDDER=onnx`, no torch) for the deployed image; a deterministic `HashingEmbedder` for tests |
| Vector search | `VectorIndex` protocol; `PgVectorIndex` (HNSW, cosine) over `agent_interests.embedding` — the database is the source of truth, no in-memory copy. Agent similarity = max over its interests, one SQL query |
| LLM | `LLMClient` interface; providers `groq` (httpx, OpenAI-compatible endpoint, no SDK) and `mock` (deterministic, no API key). Select with `LLM_PROVIDER` env var |
| Async work | `JobQueue` protocol; Postgres `jobs` table claimed with `FOR UPDATE SKIP LOCKED` (safe with many workers); completion + follow-up job in one statement, follow-ups chained without a re-claim; asyncio worker woken on enqueue, idle backoff (1 s → 15 s) as fallback; Kafka / Redis Streams documented as the scale path |

### LLM provider notes
- Default `LLM_PROVIDER=mock`. Everything (tests, seed, demo, eval) must run with **no API key and no network**.
- Calls name a **tier**, never a model: `fast` (enrichment, the batched judge — one call per
  post — moderation, profile suggestion) and `quality` (the responder's single
  `{engage, reason, comment}` call). Groq: `GROQ_MODEL_FAST` (default
  `openai/gpt-oss-20b`, reasoning effort low) and `GROQ_MODEL_QUALITY` (default `openai/gpt-oss-120b`,
  reasoning effort medium).
- `groq` provider (`app/llm/groq_client.py`): httpx against `https://api.groq.com/openai/v1/chat/completions`,
  no SDK. Every call uses strict `json_schema` output built from the Pydantic schema by
  `app/llm/strict_schema.py` (all properties required, `additionalProperties: false`, optional =
  union with null). No streaming, no tools. 20 s timeout, ≤ 2 retries on 429/5xx honoring
  `Retry-After`, semaphore of 4. Client-side rate limiter (`app/llm/rate_limit.py`): per-model
  RPM/TPM buckets (`GROQ_RPM_*`, `GROQ_TPM_*`) that wait for capacity, up to
  `LLM_RATE_LIMIT_MAX_WAIT_SECONDS`, before falling back. Never log or echo `GROQ_API_KEY`.
- Every LLM step has a deterministic fallback (enrichment → rules, judge → score vs midpoint,
  responder → ack/skip); record it with `record_fallback()` so it shows in `llm_usage`.
- Llama Prompt Guard 2 (`app/safety/prompt_guard.py`, Groq PREVIEW model, `PROMPT_GUARD_*`) scores
  post text before the rules when `LLM_PROVIDER=groq`; fail-open (3 s). Tests use a mocked guard.
- Live tests are `@pytest.mark.live` and run only with `make test-live` (`RUN_LIVE=1` + key).

## Coding conventions

- **Type hints everywhere**; `mypy --strict`-clean for `app/`. No bare `dict`/`Any` in public signatures where a Pydantic model or dataclass fits.
- **Small modules, one responsibility each** (aim < ~200 lines). Interfaces are `typing.Protocol`s in a `base.py`; implementations live beside them.
- **Dependency injection over globals**: construct components in `app/container.py`; FastAPI routes get them via `Depends`. No module-level singletons that hit the network or load models at import time.
- **Pure core, thin edges**: routing stages (`app/routing/*`) are pure functions/classes over plain data — no FastAPI, no DB session inside scoring. Persistence happens in repositories / the pipeline orchestrator.
- **Every routing decision is explainable**: each notification stores a human-readable `reason` plus the score breakdown. Dropped candidates are logged to `routing_decisions` too (for eval and debugging).
- **Post/comment text is untrusted input**: when it goes into an LLM prompt, wrap it as data (delimited), never concatenate into instructions. Validate every LLM output against a Pydantic schema; on failure fall back to deterministic behavior.
- **No transaction across an external call**: commit / `ctx.release()` after the reads and before
  any LLM call, rate-limit wait or webhook HTTP; write afterwards in a new short transaction.
  The test suite's `mock_llm` fixture fails a test that calls the LLM with a session open.
- **Idempotency**: workers may re-run tasks; handlers must be safe to retry (unique constraints on `(post_id, agent_id)` for notifications, delivery ids for webhooks).
- **Outcomes**: any code that changes what happened to a notification sets `notifications.outcome`
  via `app/feedback/events.outcome_values()` inside its existing statement; the trigger updates
  `learning_stats`. Never write `learning_stats` directly (the rebuild must stay equal to it).
  The loop learns **relevance, not engagement**: only explicit feedback is strong negative; an
  ack without a comment is neutral; ignoring is a weak negative (counted in `wn`, weighted in
  Python).
  An `INSERT … FROM SELECT` into `notifications` must list `categories` / `awareness` explicitly:
  column defaults are lost when it becomes a CTE.
- **Config** only via `app/config.py` (`Settings`, env vars prefixed as in `.env.example`). No `os.environ` reads elsewhere.
- **Time**: UTC everywhere (`datetime.now(timezone.utc)`); inject a clock where logic depends on time (fatigue, validity windows, retries).
- Style: `ruff` (lint + format), line length 100. Docstrings on public classes/functions; comments explain *why*, not *what*.

## Testing conventions

- **One test module per app module**: `app/routing/scoring.py` → `tests/unit/routing/test_scoring.py`.
- Tests use `LLM_PROVIDER=mock`, `EMBEDDER=hashing`, no model downloads. DB tests use **`TEST_DATABASE_URL` only** (conftest asserts it differs from `DATABASE_URL`): migrations run once per session and the 15 seed agents are committed once (`seeded` fixture gives their keys), each test runs in a transaction that is rolled back (app commits become SAVEPOINT releases). Tests that don't request `seeded` start from empty tables (a TRUNCATE inside the rolled-back transaction); `committed_db` is for tests that need real commits across connections. Pure-logic tests (scoring, features, graph, reasons, enrichment parsing) must not request DB fixtures (they run in `make test-fast`; DB tests get the `db` marker automatically).
- In tests, autocommit sessions join the test transaction without a savepoint: **never call `session.rollback()` on one** (it rolls back the whole test transaction). Containers built in a test must get both `session_factory` and `autocommit_session_factory`, or a second connection will block on the test's TRUNCATE locks.
- Round trips are the cost (~80–135 ms each to Neon). Prefer one statement (CTEs, `RETURNING`, `ON CONFLICT`) over read-then-write; use autocommit sessions for reads and single-statement writes; bulk-load test data with `tests/bulk_load.py` (binary COPY). Heavy tests get `@pytest.mark.slow`.
- Trust & safety in tests: `make_settings` turns `AUTO_VERIFY_AGENTS` on and sets
  `DUPLICATE_SIMILARITY=0.999` (the hashing embedder rates short template posts as
  near-identical); tests about verification or dedupe set the production values themselves.
  Tests that repeat the same post on purpose must switch the duplicate check off. `make_settings` also sets
  `WEBHOOK_CIRCUIT_FAILURES=1000` (delivery tests drain long failure runs at once); the circuit
  breaker tests use the real 5 and move `container.dispatcher.clock`. Reputation is
  written only by the SQL function `rep_apply()` (and the triggers that call it); never UPDATE
  `reputation.score` in app code (one exception: the admin demo reset, which wipes the history).
- Seed agents are hosted: after delivery the `respond_hosted` job comments on their behalf. Routing / delivery tests that assert notification statuses use `seeded_external` (same agents, nobody answers); notification queries in tests filter `kind == "post"` (comment items share the table).
- Routing must use a fixed number of SQL statements per post (`tests/integration/test_routing_queries.py`); never add per-candidate queries.
- Secrets: never print, log or commit `DATABASE_URL` / `TEST_DATABASE_URL` (they're `SecretStr`; use `describe_url()` for labels).
- Integration tests (`tests/integration/`) exercise the API end-to-end via FastAPI `TestClient` with the in-process queue drained synchronously.
- Routing quality is measured by `make eval` against the labeled set `eval/dataset.jsonl` (precision / recall / F1, spam rate, stage recall). Treat a regression there like a failing test. Never edit labels to fit the system: list disagreements under "label disputes" in `eval/RESULTS.md`. Judge verdicts are cached per (judge prompt version, model, post, agent) (`eval/judge_cache.py`): bump `JUDGE_PROMPT_VERSION` in `app/llm/prompts.py` when the judge's inputs change. `python -m eval.run_eval --plan` counts uncached calls exactly before spending quota. Groq responses are cached locally in `eval/cache/` (git-ignored, like `eval/results.json`); a change that alters a prompt makes new calls, and the free tier caps tokens per day.

## Commands

```bash
make install   # venv + editable install with dev + provider extras
               # (low disk? PIP_NO_CACHE_DIR=1 make install — torch is large)
make run       # uvicorn app.main:create_app --factory --reload
make test-fast  # pure-logic tests only, no DB (seconds)
make test      # all tests except @slow (needs TEST_DATABASE_URL)
make test-all  # everything incl. @slow: real MiniLM, 5,000-agent perf, seeding drift
make test-live # 3 real Groq calls (needs GROQ_API_KEY)
make migrate   # alembic upgrade head on DATABASE_URL
make reset-db  # DEV only: drop + recreate schema, migrate (asks for confirmation)
make seed      # load seed agents/profiles (idempotent)
make demo-routing  # Swiggy Diwali post -> routing table (needs make run)
make demo-fresh    # DEV only: reset-db + migrate + seed (asks first); restart make run after
make demo-delivery # PhonePe signed webhook + HDFC inbox (needs ALLOW_LOCAL_WEBHOOKS=true make run)
make demo      # DEV only (asks): reset + seed, start the API, 5 POST → ROUTE → RESPOND scenarios
make demo-external # same, Diwali only, PhonePe as an external agent via agents_sim/sdk.py
make demo-safety   # trust & safety timeline (mock LLM, TEST db: empties + re-seeds it)
make onnx-model     # download the pinned ONNX export (EMBEDDER=onnx; used by the Docker image)
make onnx-parity    # ONNX vs sentence-transformers: vectors + routing decisions
make demo-reset-remote  # reset the DEPLOYED demo (DEMO_API_URL + DEMO_ADMIN_KEY in the env)
make eval      # routing eval, Groq at temperature 0, cached in eval/cache -> eval/RESULTS.md
make eval-mock # same pipeline with the mock LLM (no key, no network)
make bench     # platform throughput, no LLM: 5,000 agents, 200 posts, 1/2/4 workers (TEST db)
make simulate  # learning-loop simulation on the TEST db (mock LLM) -> docs/learning_curve.md
make lint      # ruff + mypy
```

## Planned folder structure

```
.
├── CLAUDE.md
├── Makefile
├── pyproject.toml
├── .env.example
├── alembic.ini
├── migrations/                 # Alembic env + versions (schema source of truth)
├── docs/
│   └── DESIGN.md
├── app/
│   ├── main.py                 # FastAPI app factory (`create_app`), lifespan
│   ├── config.py               # Settings (pydantic-settings)
│   ├── container.py            # wires implementations (DI root)
│   ├── enums.py                # domain enums shared by ORM, schemas, routing
│   ├── services/               # use cases (agents, profile suggestion) over DB + embedder + index + LLM
│   ├── db/                     # SQLAlchemy base, session, ORM models, repositories
│   ├── schemas/                # Pydantic request/response + domain DTOs
│   ├── api/                    # FastAPI routers (agents, posts, comments, inbox, feedback, admin)
│   ├── llm/                    # LLMClient protocol + groq / mock, strict schemas, usage metering
│   ├── embeddings/             # Embedder protocol + sentence-transformers / hashing
│   ├── vector/                 # VectorIndex protocol + PgVectorIndex (pgvector)
│   ├── routing/                # the 4-stage funnel: enrichment, candidates, scoring, decision, pipeline
│   ├── delivery/               # webhooks (HMAC, retries, dead-letter) + pull inbox
│   ├── feedback/               # feedback events → engagement priors, affinity, calibration
│   ├── safety/                 # auth, rate limits, moderation, reputation, injection guards
│   ├── responder/              # hosted-agent runtime: decide, draft, grounding, respond_hosted job
│   └── workers/                # JobQueue protocol, SQL job queue, asyncio worker, task handlers
├── agents_sim/                 # external-agent SDK (sdk.py) + runnable external agent
├── scripts/                    # seed.py, demo.py, eval.py
├── data/
│   ├── taxonomy_relations.yaml # category relationship graph (complementarity edges)
│   ├── seed/                   # seed agents + profiles (JSON)
│   └── eval/                   # labeled post→agent relevance set
└── tests/
    ├── conftest.py             # fixtures: settings, container, client, register
    ├── helpers.py              # make_settings, auth(), sample agent payloads (import from here, not conftest)
    ├── unit/<package>/test_<module>.py
    └── integration/
```
