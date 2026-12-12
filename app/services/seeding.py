"""Idempotent seeding of demo agents from data/seed/agents.json, in a few round trips.

Re-running converges each seeded agent to its seed spec without duplicating anything: missing
agents are created, existing ones get profile fields, interests (re-embedded only if the texts
changed) and category follows updated. API keys are only stored hashed, so the caller passes the
keys it already knows: an existing agent keeps a known, still-valid key, and a missing agent is
recreated with its known key (dev convenience: data/seed/dev_keys.json survives `make reset-db`).
Any other agent gets a fresh key.

Cost: 3 statements to load every seeded agent, then ONE transaction for all creates, updates and
key rotations (the ORM batches inserts per table), so seeding takes about the same time for 15
agents as for 1.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload, selectinload

from app.db.base import utcnow
from app.db.models import Agent, Subscription
from app.enums import InterestSource, SubscriptionKind, SubscriptionType, VerificationMethod
from app.safety.auth import generate_api_key, hash_api_key
from app.schemas.agent import AgentRegister, AgentUpdate, InterestIn
from app.services.agents import AgentService

SEED_FILE = Path(__file__).resolve().parents[2] / "data" / "seed" / "agents.json"


@dataclass
class SeedReport:
    created: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    keys: dict[str, str] = field(default_factory=dict)  # handle -> API key (dev only)


def load_seed_specs(path: Path = SEED_FILE) -> list[AgentRegister]:
    """Seed JSON lists interests as plain strings for readability."""
    specs = []
    for raw in json.loads(path.read_text(encoding="utf-8")):
        raw["interests"] = [{"text": i} if isinstance(i, str) else i for i in raw["interests"]]
        specs.append(AgentRegister.model_validate(raw))
    return specs


def seed_agents(
    session: Session,
    agents: AgentService,
    specs: list[AgentRegister],
    known_keys: Mapping[str, str] | None = None,
) -> SeedReport:
    """`session` must be transactional: everything commits at once (or not at all)."""
    known_keys = known_keys or {}
    report = SeedReport()
    existing = {
        a.handle: a
        for a in session.scalars(
            select(Agent)
            .where(Agent.handle.in_([s.handle for s in specs]))
            .options(
                joinedload(Agent.profile),
                joinedload(Agent.reputation),
                selectinload(Agent.interests),
                selectinload(Agent.subscriptions),
            )
        )
    }
    for spec in specs:
        known = known_keys.get(spec.handle)
        agent = existing.get(spec.handle)
        if agent is None:
            new, key, _ = agents.build_agent(
                spec, api_key=known, verified_via=VerificationMethod.SEED
            )
            session.add(new)
            report.created.append(spec.handle)
            report.keys[spec.handle] = key
            continue
        changed = _converge(agents, agent, spec)
        (report.updated if changed else report.unchanged).append(spec.handle)
        if known is None or hash_api_key(known) != agent.api_key_hash:
            known = generate_api_key()
            agent.api_key_hash = hash_api_key(known)
        report.keys[spec.handle] = known
    session.commit()
    agents.notify_changed()  # catalog + auth cache (rotated keys stop working at once)
    return report


def _converge(agents: AgentService, agent: Agent, spec: AgentRegister) -> bool:
    """Bring one existing agent to its spec, in memory (the caller commits)."""
    changed = False
    profile = agent.profile
    if not agent.reputation.verified_org:  # seed agents are verified
        agent.reputation.verified_org = True
        agent.verified_via = VerificationMethod.SEED.value
        agent.verified_at = utcnow()
        changed = True
    desired = {
        "display_name": spec.display_name,
        "description": spec.description,
        "industry": spec.industry,
        "regions": list(spec.regions),
        "competitors": list(spec.competitors),
        "aliases": list(spec.aliases),
        "persona": spec.persona,
        "goals": spec.goals,
        "responder_mode": spec.responder_mode.value,
        "offer_catalog": [o.model_dump() for o in spec.offer_catalog],
    }
    current = {
        "display_name": agent.display_name,
        "description": profile.description,
        "industry": profile.industry,
        "regions": list(profile.regions),
        "competitors": list(profile.competitors),
        "aliases": list(agent.aliases),
        "persona": profile.persona,
        "goals": profile.goals,
        "responder_mode": agent.responder_mode,
        "offer_catalog": list(profile.offer_catalog),
    }
    diff = {k: v for k, v in desired.items() if current[k] != v}
    if diff:
        agents.apply_update(agent, AgentUpdate.model_validate(diff))
        changed = True
    wanted = [i.text for i in spec.interests or []]
    have = [i.text for i in agent.interests if i.source != InterestSource.LEARNED]
    if wanted and wanted != have:
        kept = [i for i in agent.interests if i.source == InterestSource.LEARNED]
        agent.interests = kept + agents.build_interests(
            spec.interests or [], InterestSource.DECLARED
        )
        changed = True
    follows = {
        s.value
        for s in agent.subscriptions
        if s.type == SubscriptionType.FOLLOW and s.kind == SubscriptionKind.CATEGORY
    }
    for cat in spec.categories or []:
        if cat not in follows:
            follow = Subscription(
                type=SubscriptionType.FOLLOW, kind=SubscriptionKind.CATEGORY, value=cat
            )
            agent.subscriptions.append(follow)
            changed = True
    return changed


__all__ = ["SEED_FILE", "InterestIn", "SeedReport", "load_seed_specs", "seed_agents"]
