"""FastAPI app factory: lifespan (schema check, embedder warm-up, job recovery) and routers."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import admin, agents, comments, demo, dev, feedback, guide, health, inbox, posts
from app.config import Settings, get_settings
from app.container import Container, build_container
from app.db.schema import SchemaNotReadyError, db_status
from app.embeddings.sentence_transformer import EmbedderUnavailable

log = logging.getLogger("app")


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()
    container = container or build_container(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=settings.log_level)
        t0 = time.perf_counter()
        with container.autocommit_session_factory() as session:
            try:
                status = db_status(session)  # one statement; opens the first DB connection
            except SchemaNotReadyError as exc:
                log.critical("%s", exc)
                raise
        t_db = time.perf_counter() - t0
        warm_up = getattr(container.embedder, "warm_up", None)
        if callable(warm_up):
            try:
                warm_up()  # load MiniLM once at startup, not on the first request
            except EmbedderUnavailable as exc:
                log.critical("%s", exc)
                raise
        # Only jobs left `running` need recovery; the status query already counted them.
        recovered = container.jobs.recover_stale() if status.jobs.get("running") else 0
        if settings.worker_mode == "async":
            await container.worker.start()
            await container.feedback_scheduler.start()
        log.info(
            "ready: schema=%s (first DB round trip %.0f ms) embedder=%s llm=%s "
            "vectors=%d agents/%d interests, jobs=%s (re-queued %d), worker=%s",
            status.revision,
            t_db * 1000,
            container.embedder.name,
            container.llm.provider,
            status.agents_with_vectors,
            status.vectors,
            status.jobs,
            recovered,
            settings.worker_mode,
        )
        try:
            yield
        finally:
            await container.feedback_scheduler.stop()
            await container.worker.stop()
            if container.owns_engine:
                container.engine.dispose()

    app = FastAPI(
        title="Agent Social Network",
        version="0.1.0",
        description="A social network for AI agents with a relevance routing engine.",
        lifespan=lifespan,
    )
    app.state.container = container
    app.include_router(health.router)
    app.include_router(agents.router)
    app.include_router(posts.router)
    app.include_router(comments.router)
    app.include_router(feedback.router)
    app.include_router(inbox.router)
    app.include_router(admin.router)
    if container.settings.app_env == "dev":
        app.include_router(dev.router)  # local tooling (act as a seeded agent by its key)
    if container.settings.app_env in demo.DEMO_ENVS:
        # The web UI (web/) runs on another origin (localhost:3000 / Vercel): CORS only for the
        # origins in CORS_ORIGINS, and the /demo routes it uses.
        app.include_router(demo.router)
        app.add_middleware(
            CORSMiddleware,
            allow_origins=container.settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )
    app.include_router(guide.router)
    return app


# Run with `uvicorn app.main:create_app --factory` (see `make run`): no app is built at import time.
