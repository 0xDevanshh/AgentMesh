"""/health (liveness + component status) and /v1/taxonomy."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.api.deps import ContainerDep
from app.db.schema import DbStatus, db_status
from app.enums import Intent
from app.llm.base import LLMTier
from app.routing.taxonomy import CATEGORIES

router = APIRouter(tags=["meta"])


@router.get("/health")
def health(c: ContainerDep) -> dict[str, Any]:
    status: DbStatus | None = None
    try:
        with c.autocommit_session_factory() as session:
            status = db_status(session)  # one round trip: schema, vectors, job counts
    except Exception:  # health must report, not raise
        status = None
    db_ok = status is not None
    return {
        "status": "ok" if db_ok else "degraded",
        "db": "ok" if db_ok else "error",
        "embedder": c.embedder.name,
        "vector_index": {
            "backend": "pgvector",
            "agents": status.agents_with_vectors if status else 0,
            "vectors": status.vectors if status else 0,
        },
        "llm": {
            "provider": c.llm.provider,
            "fast": c.llm.model_for(LLMTier.FAST),
            "quality": c.llm.model_for(LLMTier.QUALITY),
        },
        "jobs": status.jobs if status else None,
        "worker": {"mode": c.settings.worker_mode, "running": c.worker.running},
    }


@router.get("/v1/taxonomy")
def taxonomy() -> dict[str, Any]:
    return {
        "categories": [
            {"id": cat.id, "name": cat.name, "description": cat.description} for cat in CATEGORIES
        ],
        "intents": [i.value for i in Intent],
    }
