PYTHON ?= python3.11
VENV   ?= .venv
BIN    := $(VENV)/bin
PY     := $(BIN)/python
EMBEDDING_MODEL ?= sentence-transformers/all-MiniLM-L6-v2
# The model is downloaded once by `make install`; everything else runs offline.
OFFLINE := HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

.DEFAULT_GOAL := help
.PHONY: help install model onnx-model onnx-parity migrate reset-db run ui test test-fast test-live test-all seed demo demo-external demo-fresh demo-routing demo-delivery demo-safety demo-reset-remote eval eval-mock bench simulate lint fmt clean

help: ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-13s %s\n", $$1, $$2}'

$(VENV):
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip

install: $(VENV) ## Create venv, install app + dev + provider extras, cache the embedding model
	$(PY) -m pip install -e ".[dev]"
	@test -f .env || cp .env.example .env
	$(MAKE) model

model: ## Download/cache the embedding model (the only step that needs the network)
	HF_HUB_OFFLINE=0 $(PY) -c "from sentence_transformers import SentenceTransformer as S; S('$(EMBEDDING_MODEL)', device='cpu'); print('cached $(EMBEDDING_MODEL)')"

onnx-model: ## Download the ONNX export of the embedding model (EMBEDDER=onnx; pinned + checksummed)
	$(PY) -m scripts.fetch_onnx_model

onnx-parity: ## Check EMBEDDER=onnx reproduces sentence-transformers (vectors + routing; offline)
	$(OFFLINE) $(PY) -m eval.onnx_parity

migrate: ## Apply Alembic migrations to DATABASE_URL (Postgres + pgvector)
	$(BIN)/alembic upgrade head

reset-db: ## DEV only: drop + recreate schema 'public' on DATABASE_URL, then migrate (asks first)
	$(PY) -m scripts.reset_db

run: ## Run the API with autoreload
	$(OFFLINE) $(BIN)/uvicorn app.main:create_app --factory --reload --port 8000

ui: ## Web UI: API (APP_ENV=dev) on :8000 + Next.js on :3000; Ctrl-C stops both
	@test -d web/node_modules || (cd web && npm install --no-audit --no-fund)
	@echo ""; echo "  UI:  http://localhost:3000    API: http://localhost:8000"; echo ""
	@trap 'kill 0' INT TERM; \
	APP_ENV=dev $(OFFLINE) $(BIN)/uvicorn app.main:create_app --factory --port 8000 & \
	(cd web && NEXT_TELEMETRY_DISABLED=1 npm run dev) & \
	wait

TEST_ENV := $(OFFLINE) LLM_PROVIDER=mock EMBEDDER=hashing

test: ## Run the test suite except @slow (mock LLM, hashing embedder, TEST_DATABASE_URL)
	$(TEST_ENV) $(BIN)/pytest

test-fast: ## Pure-logic tests only: no database, runs in seconds
	$(TEST_ENV) $(BIN)/pytest -m "not db"

test-live: ## Live Groq smoke tests (real API calls; needs GROQ_API_KEY in .env)
	$(TEST_ENV) RUN_LIVE=1 $(BIN)/pytest tests/live

test-all: ## Everything, including @slow (real MiniLM, 5,000-agent perf, seeding drift)
	$(TEST_ENV) RUN_SLOW=1 $(BIN)/pytest

seed: ## Load seed agents and profiles into the database (idempotent; run make migrate first)
	$(OFFLINE) $(PY) -m scripts.seed

demo: ## DEV only: reset + seed (asks first), start the API, run 5 POST -> ROUTE -> RESPOND scenarios
	$(OFFLINE) $(PY) -m scripts.demo

demo-external: ## Like demo, Diwali scenario only, with PhonePe as an EXTERNAL agent (SDK + webhook)
	$(OFFLINE) $(PY) -m scripts.demo --external phonepe

demo-routing: ## Post the Swiggy Diwali offer to a running server and print its routing table
	$(PY) -m scripts.demo_routing

demo-fresh: ## DEV only: reset-db (asks first) + migrate + seed, so demos start with no fatigue
	$(PY) -m scripts.reset_db
	$(OFFLINE) $(PY) -m scripts.seed
	@echo "Restart 'make run' now: a running server caches agents and API keys (up to 30-60 s)."

demo-delivery: ## PhonePe webhook (local signed receiver) + HDFC inbox for the Diwali post (needs make run with ALLOW_LOCAL_WEBHOOKS=true)
	$(PY) -m scripts.demo_delivery

eval: ## Routing eval on eval/dataset.jsonl with Groq (cached in eval/cache) -> eval/RESULTS.md
	TQDM_DISABLE=1 $(OFFLINE) $(PY) -m eval.run_eval

eval-mock: ## Same eval with the mock LLM (no key, no network) -> eval/RESULTS_mock.md
	TQDM_DISABLE=1 $(OFFLINE) $(PY) -m eval.run_eval --mock

bench: ## Platform throughput, no LLM: 5,000 agents, 200 posts, 1/2/4 workers (TEST db; empties it)
	TQDM_DISABLE=1 $(OFFLINE) $(PY) -m eval.bench

demo-safety: ## Trust & safety timeline on the TEST database (mock LLM; empties and re-seeds it)
	TQDM_DISABLE=1 $(OFFLINE) $(PY) -m scripts.demo_safety

demo-reset-remote: ## Reset the DEPLOYED demo (needs DEMO_API_URL and DEMO_ADMIN_KEY in the env)
	$(PY) -m scripts.demo_reset_remote

simulate: ## Learning-loop simulation on the TEST database (mock LLM) -> docs/learning_curve.md
	$(OFFLINE) $(PY) -m scripts.simulate_feedback

lint: ## Ruff lint + mypy
	$(BIN)/ruff check app tests scripts
	$(BIN)/mypy

fmt: ## Format code
	$(BIN)/ruff format app tests scripts
	$(BIN)/ruff check --fix app tests scripts

clean: ## Remove caches (the database lives in Postgres: see make reset-db)
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
