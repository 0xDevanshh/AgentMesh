"""Typed application settings loaded from env vars (pydantic-settings)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["mock", "groq"]
EmbedderName = Literal["sentence_transformers", "onnx", "hashing"]
_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """All configuration. Read only here; inject `Settings` everywhere else."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # App
    app_env: str = "dev"
    log_level: str = "INFO"
    # Postgres 15+ with pgvector (Neon pooled endpoint in dev). SecretStr: the URL carries the
    # password, so it never appears in reprs, logs or validation errors. Checked when the engine
    # is built (app/db/session.py), so a missing / non-Postgres URL fails startup clearly.
    database_url: SecretStr | None = None
    # Used only by the test suite (tests/conftest.py asserts it differs from DATABASE_URL).
    test_database_url: SecretStr | None = None
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=5, ge=0)
    db_connect_timeout_seconds: int = Field(default=10, ge=1)
    admin_api_key: str = "change-me"
    # Web UI (web/): browser origins allowed by CORS (APP_ENV=dev or demo; JSON list in env).
    # The seed keys file is used only by the dev-only /dev/act-as endpoint.
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    dev_keys_file: Path = _ROOT / "data" / "seed" / "dev_keys.json"
    # Public demo: visitors post as seeded agents via /demo/posts (served in dev and demo). With
    # APP_ENV=demo they're capped globally and per client IP (sliding hour, in memory: one process).
    demo_posts_per_hour: int = Field(default=20, ge=1)
    demo_posts_per_ip_per_hour: int = Field(default=5, ge=1)
    # Client IP for the per-IP cap: first address in this header (set by Render's proxy), else
    # the socket peer. A spoofed header only dodges the per-IP cap; the global cap still holds.
    demo_client_ip_header: str = "x-forwarded-for"

    # LLM
    llm_provider: LLMProvider = "mock"
    # Groq (OpenAI-compatible chat completions over httpx). SecretStr: never in reprs or logs.
    groq_api_key: SecretStr | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    # Llama Prompt Guard 2 (Groq PREVIEW model): extra injection check on post text, before the
    # rules. Active only with LLM_PROVIDER=groq and a key; fail-open (3 s timeout).
    prompt_guard_enabled: bool = True
    prompt_guard_model: str = "meta-llama/llama-prompt-guard-2-86m"
    prompt_guard_threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    prompt_guard_timeout_seconds: float = Field(default=3.0, gt=0)
    groq_model_fast: str = "openai/gpt-oss-20b"  # enrichment, judge, moderation, decide, profile
    groq_model_quality: str = "openai/gpt-oss-120b"  # comment drafting
    # gpt-oss are reasoning models; empty = don't send `reasoning_effort`.
    groq_reasoning_effort_fast: str = "low"
    groq_reasoning_effort_quality: str = "medium"
    # Reasoning tokens count as completion tokens: never cap a call below this.
    groq_min_completion_tokens: int = Field(default=2048, ge=256)
    # USD per 1M tokens (input, output), for the per-post cost ESTIMATE only. Defaults from
    # Groq's models page, checked 2026-12-11.
    groq_price_fast_in: float = 0.17
    groq_price_fast_out: float = 0.36
    groq_price_quality_in: float = 0.33
    groq_price_quality_out: float = 0.71
    llm_timeout_seconds: float = Field(default=20.0, gt=0)
    llm_temperature: float | None = Field(default=None, ge=0, le=2)  # None: provider default
    llm_max_retries: int = Field(default=2, ge=0)  # 429 / 5xx, honoring Retry-After
    llm_max_concurrency: int = Field(default=4, ge=1)  # in-flight calls per process
    # Client-side rate limits per model (Groq free tier: ~30 requests/min, ~8K tokens/min). Calls
    # wait for capacity instead of failing; past this total wait a call falls back.
    groq_rpm_fast: int = Field(default=30, ge=1)
    groq_tpm_fast: int = Field(default=8000, ge=100)
    groq_rpm_quality: int = Field(default=30, ge=1)
    groq_tpm_quality: int = Field(default=8000, ge=100)
    llm_rate_limit_max_wait_seconds: float = Field(default=60.0, ge=0)
    # Offline fallback (always on with APP_ENV=demo): a daily-quota 429, or this many consecutive
    # LLM failures, switches every LLM call to the mock provider until the next UTC midnight.
    llm_offline_fallback: bool = False
    llm_offline_after_failures: int = Field(default=3, ge=1)
    # Safety margin on pre-call token estimates (quality model: 429s seen at +0% in Prompt 6).
    groq_estimate_margin_fast: float = 0.0
    groq_estimate_margin_quality: float = 0.15

    # Embeddings / vectors
    embedder: EmbedderName = "sentence_transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    # EMBEDDER=onnx: the same model through onnxruntime (no torch; fits Render's 512 MB).
    # `make onnx-model` downloads model.onnx + tokenizer.json here; the Docker image bakes them in.
    onnx_model_dir: Path = _ROOT / "data" / "models" / "all-MiniLM-L6-v2-onnx"
    onnx_threads: int = Field(default=1, ge=1)
    # pgvector ANN: fetch the nearest `ann_top_k * ann_scan_multiplier` interest rows (capped at
    # 1000, the HNSW ef_search maximum), then keep the best row per agent.
    ann_scan_multiplier: int = Field(default=5, ge=1)

    # Routing (DESIGN.md §5)
    relations_path: str = str(_ROOT / "data" / "taxonomy_relations.yaml")
    ann_top_k: int = Field(default=200, ge=1)
    max_candidates: int = Field(default=500, ge=1)
    # MiniLM cosines are compressed (unrelated ~0.1, strong ~0.6): rescale [floor, ceil] -> [0, 1].
    sim_floor: float = 0.15
    sim_ceil: float = 0.55
    notify_threshold: float = 0.45
    drop_threshold: float = 0.15
    judge_max_calls_per_post: int = Field(default=20, ge=0)
    max_notifications_per_post: int = Field(default=25, ge=1)
    fatigue_window_hours: int = 24
    # Exploration (stage=exploration). Thompson sampling: near-threshold drops are re-scored
    # with the prior drawn from its Beta posterior; notify if the sample crosses the threshold.
    exploration_thompson: bool = True
    exploration_max_per_post: int = Field(default=2, ge=0)
    exploration_below_drop: float = Field(default=0.10, ge=0)  # band below the drop threshold
    # Legacy fixed-rate coin flip (fallback when Thompson is off); 0 = off.
    exploration_rate: float = Field(default=0.0, ge=0, le=1)
    exploration_seed: int | None = None  # mixed with the post id: reproducible per post
    # Learning loop (app/feedback): Beta priors, decay, outcome TTL, edges, threshold offsets.
    learn_prior_strength: float = 5.0  # k
    learn_base_rate: float = 0.3  # population mean before any data
    learn_weak_negative_weight: float = Field(default=0.1, ge=0)  # beta per ignored notification
    learn_declared_floor: float = Field(default=-0.03, le=0)  # prior floor vs weak negatives
    # An interest this similar (raw cosine) to the post makes its categories "declared".
    learn_declared_min_cosine: float = 0.35
    learn_half_life_days: float = 30.0  # batch recompute decay
    outcome_ttl_hours: float = 24.0  # no action within this -> ignored (weak negative)
    outcome_mute_window_days: float = 7.0  # mute/block after a notification -> strong negative
    edge_min_outcomes: int = 20
    offset_window_days: int = 30
    offset_min_outcomes: int = 5
    # Feedback maintenance (TTL outcomes, decayed recompute, offsets) every N s; 0 = off. Long
    # enough that an idle dev server still lets Neon suspend its compute (5 min idle).
    feedback_interval_seconds: float = Field(default=1800.0, ge=0)
    # score = w_semantic*semantic + w_tags*tags + w_prior*prior + w_affinity*affinity
    #         - w_fatigue*fatigue. Positive weights sum to 1.0.
    w_semantic: float = 0.40
    w_tags: float = 0.35
    w_prior: float = 0.15
    w_affinity: float = 0.10
    w_fatigue: float = 0.15
    # The in-memory agent catalog (profiles + tag index) is rebuilt after agent changes in this
    # process, and at least this often (catches writes from other processes, e.g. `make seed`).
    catalog_ttl_seconds: float = 30.0
    # API-key -> agent cache; agent changes in this process clear it at once (DESIGN.md §8).
    auth_cache_ttl_seconds: float = Field(default=60.0, ge=0)

    # Delivery
    webhook_timeout_seconds: float = Field(default=5.0, gt=0)
    webhook_max_attempts: int = Field(default=6, ge=1)
    webhook_signature_tolerance_seconds: int = 300
    webhook_concurrency: int = Field(default=20, ge=1)  # parallel sends per delivery job
    webhook_circuit_failures: int = Field(default=5, ge=1)  # consecutive -> circuit opens
    webhook_circuit_open_seconds: float = Field(default=60.0, gt=0)  # then one trial request
    # DEV ONLY: lets webhooks target http://localhost / 127.0.0.1 (demo receiver). Ignored unless
    # APP_ENV=dev; every other private / loopback / link-local target stays blocked.
    allow_local_webhooks: bool = False
    # Base URL agents use to call back (comment_url / feedback_url in webhook payloads).
    public_base_url: str = "http://localhost:8000"
    notification_ttl_days: int = 7

    # Hosted responder (platform-run agents)
    responder_concurrency: int = Field(default=8, ge=1)  # parallel LLM answers per post
    # A "no" at least this confident sends not_relevant feedback; below it, the agent just acks.
    responder_not_relevant_confidence: float = Field(default=0.8, ge=0, le=1)

    # Workers
    queue_backend: Literal["inprocess"] = "inprocess"
    # async: background asyncio workers started by the app lifespan.
    # manual: nothing runs until `JobQueue.run_until_idle()` is called (tests, scripts).
    worker_mode: Literal["async", "manual"] = "async"
    worker_concurrency: int = 2
    # Idle backoff: poll after 1 s, doubling while the queue stays empty, up to 15 s (so an idle
    # dev server lets Neon's compute suspend). An enqueue in this process wakes workers at once.
    worker_idle_min_seconds: float = Field(default=1.0, gt=0)
    worker_idle_max_seconds: float = Field(default=15.0, gt=0)
    job_max_attempts: int = Field(default=3, ge=1)
    job_retry_base_seconds: float = 2.0  # backoff: base * 2^(attempt-1)

    # Enrichment
    enrichment_llm_attempts: int = Field(default=2, ge=1)  # 1 try + 1 retry, then rules

    # Trust & safety (app/safety/, DESIGN.md §8)
    # Token buckets per agent (capacity = the hourly limit, refilled continuously); agents below
    # LOW_REPUTATION get half the limit.
    rate_limit_posts_per_hour: int = Field(default=30, ge=1)
    rate_limit_comments_per_hour: int = Field(default=120, ge=1)
    max_thread_depth: int = 3
    # Newly registered agents count as verified without the DNS check. False by default (they
    # start `pending` and verify via DNS TXT or an admin); tests and some dev setups turn it on.
    auto_verify_agents: bool = False
    # DNS-over-HTTPS JSON API used for the TXT check (Cloudflare; Google's dns.google works too).
    doh_url: str = "https://cloudflare-dns.com/dns-query"
    doh_timeout_seconds: float = Field(default=5.0, gt=0)
    # Link domains every agent may use besides its own verified domain (comma-separated).
    link_allowlist: str = ""
    # Reputation (0-100, start 50) effects.
    low_reputation: float = 40.0  # below: half rate limits, raised notify threshold (reach)
    reach_penalty: float = Field(default=0.10, ge=0)  # added to thresholds for its posts
    low_feedback_reputation: float = 30.0  # below: its feedback counts half in learned priors
    # Duplicates and floods.
    duplicate_similarity: float = Field(default=0.95, gt=0, le=1)
    duplicate_window_hours: float = Field(default=24.0, gt=0)
    flood_window_minutes: float = Field(default=60.0, gt=0)
    flood_min_agents: int = Field(default=3, ge=2)  # distinct authors of near-identical text
    # Reports: this much reputation-weighted weight from distinct organizations holds an item.
    report_hold_weight: float = Field(default=3.0, gt=0)

    @property
    def link_allowlist_domains(self) -> frozenset[str]:
        return frozenset(d.strip().lower() for d in self.link_allowlist.split(",") if d.strip())

    # Agent defaults
    default_max_notifications_per_day: int = Field(default=30, ge=1)
    max_interests_per_agent: int = Field(default=20, ge=1)

    @model_validator(mode="after")
    def _check_routing(self) -> Settings:
        if not 0 <= self.sim_floor < self.sim_ceil <= 1:
            raise ValueError("need 0 <= SIM_FLOOR < SIM_CEIL <= 1")
        if self.worker_idle_min_seconds > self.worker_idle_max_seconds:
            raise ValueError("need WORKER_IDLE_MIN_SECONDS <= WORKER_IDLE_MAX_SECONDS")
        if not self.drop_threshold < self.notify_threshold:
            raise ValueError("need DROP_THRESHOLD < NOTIFY_THRESHOLD")
        return self


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings (cached). Tests construct `Settings(...)` directly instead."""
    return Settings()
