"""Dependency-injection root: builds the Postgres engine, Embedder, LLMClient, queue, services.

Vector search needs no component here: PgVectorIndex is bound to a session per routing call.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.db.models import EMBEDDING_DIM
from app.db.session import create_db_engine, create_session_factory
from app.delivery.circuit_breaker import BreakerConfig
from app.delivery.dispatcher import NotificationDispatcher
from app.delivery.retry import RetryPolicy
from app.delivery.url_guard import Resolver, system_resolver
from app.delivery.webhook import WebhookClient
from app.embeddings.base import Embedder
from app.embeddings.factory import build_embedder
from app.feedback.recompute import FeedbackMaintenance
from app.feedback.scheduler import FeedbackScheduler
from app.llm.base import LLMClient
from app.llm.factory import build_llm
from app.responder.job import HostedResponder
from app.responder.responder import Responder
from app.routing.engine import EngineConfig, RoutingEngine
from app.routing.enrichment import Enricher
from app.routing.features import ColdStartSignals
from app.routing.judge import Judge
from app.routing.pipeline import RoutingPipeline
from app.routing.relations import CategoryGraph
from app.safety.auth_cache import AuthCache
from app.safety.prompt_guard import DisabledPromptGuard, GroqPromptGuard, PromptGuard
from app.safety.verification import DohClient
from app.services.agents import AgentService
from app.services.catalog import CatalogCache
from app.services.comments import CommentService
from app.services.demo_limits import DemoPostLimiter
from app.services.posts import PostService
from app.workers.queue import SQLJobQueue
from app.workers.tasks import PostPipeline
from app.workers.worker import AsyncWorker


@dataclass
class Container:
    settings: Settings
    engine: Engine
    session_factory: sessionmaker[Session]  # transactional (BEGIN ... COMMIT)
    autocommit_session_factory: sessionmaker[Session]  # reads, single-statement writes
    embedder: Embedder
    llm: LLMClient
    agents: AgentService
    enricher: Enricher
    graph: CategoryGraph
    catalog: CatalogCache
    router: RoutingPipeline
    jobs: SQLJobQueue
    worker: AsyncWorker
    posts: PostService
    comments: CommentService
    auth_cache: AuthCache
    webhooks: WebhookClient
    dispatcher: NotificationDispatcher
    responder: Responder
    feedback: FeedbackMaintenance
    feedback_scheduler: FeedbackScheduler
    doh: DohClient
    demo_limiter: DemoPostLimiter  # public demo caps (/demo/posts)
    # False when the engine was injected (tests share one): the app lifespan must not dispose it.
    owns_engine: bool = True


def build_container(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    llm: LLMClient | None = None,
    engine: Engine | None = None,
    session_factory: sessionmaker[Session] | None = None,
    autocommit_session_factory: sessionmaker[Session] | None = None,
    webhook_transport: httpx.AsyncBaseTransport | None = None,
    resolver: Resolver | None = None,
    doh_transport: httpx.BaseTransport | None = None,
) -> Container:
    """Wire production implementations.

    Tests inject an embedder / LLM, and an engine + session factories bound to one connection
    whose transaction is rolled back after each test (tests/conftest.py).
    """
    if (session_factory is None) != (autocommit_session_factory is None):
        # Both kinds must reach the same database state (in tests: the same rolled-back
        # connection); mixing would read committed data or block on the test's locks.
        raise ValueError("inject both session_factory and autocommit_session_factory, or neither")
    owns_engine = engine is None
    if engine is None:
        engine = create_db_engine(
            settings.database_url,
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            connect_timeout=settings.db_connect_timeout_seconds,
        )
    session_factory = session_factory or create_session_factory(engine)
    autocommit_session_factory = autocommit_session_factory or create_session_factory(
        engine, autocommit=True
    )
    embedder = embedder or build_embedder(settings)
    if embedder.dim != EMBEDDING_DIM:
        raise ValueError(
            f"embedder {embedder.name} has dim {embedder.dim}; the schema stores vector"
            f"({EMBEDDING_DIM}). Changing it needs a migration and a re-embed."
        )
    llm = llm or build_llm(settings)
    enricher = Enricher(llm, embedder, llm_attempts=settings.enrichment_llm_attempts)
    graph = CategoryGraph.load(settings.relations_path)  # validated: fails fast at startup
    catalog = CatalogCache(autocommit_session_factory, ttl_seconds=settings.catalog_ttl_seconds)
    auth_cache = AuthCache(ttl_seconds=settings.auth_cache_ttl_seconds)
    engine_ = RoutingEngine(Judge(llm), ColdStartSignals(), EngineConfig.from_settings(settings))
    router = RoutingPipeline(engine_, graph, catalog, settings)
    jobs = SQLJobQueue(
        session_factory,
        autocommit_session_factory=autocommit_session_factory,
        max_attempts=settings.job_max_attempts,
        retry_base_seconds=settings.job_retry_base_seconds,
    )
    PostPipeline(enricher, router, catalog).register(jobs)
    webhooks = WebhookClient(
        timeout_seconds=settings.webhook_timeout_seconds,
        concurrency=settings.webhook_concurrency,
        # The local-webhook exception only ever applies to the dev environment.
        allow_local=settings.allow_local_webhooks and settings.app_env == "dev",
        resolver=resolver or system_resolver,
        transport=webhook_transport,
    )
    dispatcher = NotificationDispatcher(
        webhooks,
        RetryPolicy(max_attempts=settings.webhook_max_attempts),
        public_base_url=settings.public_base_url,
        breaker=BreakerConfig(
            failure_threshold=settings.webhook_circuit_failures,
            open_seconds=settings.webhook_circuit_open_seconds,
        ),
    )
    dispatcher.register(jobs)
    responder = Responder(llm, not_relevant_confidence=settings.responder_not_relevant_confidence)
    HostedResponder(responder, concurrency=settings.responder_concurrency).register(jobs)

    def on_agent_change() -> None:  # committed agent changes invalidate both process caches
        catalog.invalidate()
        auth_cache.clear()

    feedback = FeedbackMaintenance(session_factory, settings, on_change=catalog.invalidate)

    return Container(
        settings=settings,
        engine=engine,
        session_factory=session_factory,
        autocommit_session_factory=autocommit_session_factory,
        embedder=embedder,
        llm=llm,
        agents=AgentService(settings, embedder, llm, on_change=on_agent_change),
        enricher=enricher,
        graph=graph,
        catalog=catalog,
        router=router,
        jobs=jobs,
        worker=AsyncWorker(
            jobs,
            concurrency=settings.worker_concurrency,
            idle_min_seconds=settings.worker_idle_min_seconds,
            idle_max_seconds=settings.worker_idle_max_seconds,
        ),
        posts=PostService(jobs, settings, embedder, catalog, guard=build_prompt_guard(settings)),
        comments=CommentService(settings),
        auth_cache=auth_cache,
        webhooks=webhooks,
        dispatcher=dispatcher,
        responder=responder,
        feedback=feedback,
        feedback_scheduler=FeedbackScheduler(feedback, settings.feedback_interval_seconds),
        doh=DohClient(settings.doh_url, settings.doh_timeout_seconds, transport=doh_transport),
        demo_limiter=DemoPostLimiter(
            settings.demo_posts_per_hour, settings.demo_posts_per_ip_per_hour
        ),
        owns_engine=owns_engine,
    )


def build_prompt_guard(settings: Settings) -> PromptGuard:
    """Llama Prompt Guard when Groq is the provider and the guard is on; otherwise disabled."""
    key = settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""
    if not (settings.prompt_guard_enabled and settings.llm_provider == "groq" and key):
        return DisabledPromptGuard()
    return GroqPromptGuard(
        key,
        base_url=settings.groq_base_url,
        model=settings.prompt_guard_model,
        threshold=settings.prompt_guard_threshold,
        timeout_seconds=settings.prompt_guard_timeout_seconds,
    )
