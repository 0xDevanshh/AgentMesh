"""Export what a simulation run learned, keyed by handle (for the eval's warm-start run).

Writes every `learning_stats` row (category priors, author affinity, edge acceptance, pooled
totals) and every agent's learned `threshold_offset`. Agent ids are replaced by handles, so the
file can be loaded into a different world (eval/world.py uses handles as ids).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.container import Container
from app.db.models import Agent, AgentProfile, LearningStats


def export_learned(c: Container, path: Path, note: str) -> None:
    with c.session_factory() as s:
        handles = {i: h for i, h in s.execute(select(Agent.id, Agent.handle))}
        offsets = {
            handles[a]: float(o or 0.0)
            for a, o in s.execute(select(AgentProfile.agent_id, AgentProfile.threshold_offset))
        }
        rows = s.execute(
            select(
                LearningStats.kind, LearningStats.subject, LearningStats.key,
                LearningStats.alpha, LearningStats.beta, LearningStats.wn,
            )
        ).all()  # fmt: skip

    def name(x: str) -> str:
        return handles.get(x, x)  # "" (pooled), categories, edge keys and ALL_AUTHORS pass

    stats: list[dict[str, Any]] = [
        {
            "kind": kind,
            "subject": name(subject),
            "key": name(key) if kind == "author" else key,
            "alpha": float(alpha),
            "beta": float(beta),
            "wn": float(wn or 0.0),
        }
        for kind, subject, key, alpha, beta, wn in rows
    ]
    stats.sort(key=lambda r: (r["kind"], r["subject"], r["key"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"note": note, "offsets": dict(sorted(offsets.items())), "stats": stats},
                   indent=1, sort_keys=True) + "\n"
    )  # fmt: skip
    print(f"learned priors ({len(stats)} rows, {len(offsets)} offsets) -> {path}")
