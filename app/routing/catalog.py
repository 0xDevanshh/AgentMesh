"""In-memory snapshot of every routable agent: filter view, follows, interests, budgets.

Routing reads only this snapshot (plus the VectorIndex), never the ORM, so the funnel stays pure
and a post costs no per-candidate queries. Built by `app/services/catalog.py`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from app.enums import AgentStatus, SubscriptionKind, SubscriptionType
from app.routing.entities import AgentDirectory, AgentNames
from app.routing.filters import AgentView
from app.routing.tag_index import TagIndex


@dataclass(frozen=True)
class CandidateProfile:
    view: AgentView
    description: str = ""
    interests: Mapping[str, str] = field(default_factory=dict)  # interest id -> text
    daily_budget: int = 30
    threshold_offset: float = 0.0
    aliases: tuple[str, ...] = ()  # for entity resolution (AgentDirectory)
    offer_titles: tuple[str, ...] = ()  # catalog offer titles: lets the judge check a real action
    reputation: float = 50.0  # 0-100 (app/safety/reputation.py)

    @property
    def org(self) -> str:
        """Organization key: org_id, or the handle for an agent without one."""
        return self.view.org_id or self.view.handle

    @property
    def agent_id(self) -> str:
        return self.view.agent_id

    def follows(self, kind: SubscriptionKind) -> dict[str, float]:
        """value -> weight of this agent's follow subscriptions of one kind."""
        return {
            s.value: s.weight
            for s in self.view.subscriptions
            if s.type is SubscriptionType.FOLLOW and s.kind is kind
        }


_INDEXED_KINDS = (SubscriptionKind.CATEGORY, SubscriptionKind.ENTITY, SubscriptionKind.AUTHOR)


class AgentCatalog:
    def __init__(self, profiles: Iterable[CandidateProfile]) -> None:
        self._by_id: dict[str, CandidateProfile] = {}
        self._by_handle: dict[str, CandidateProfile] = {}
        self.tag_index = TagIndex()
        self._directory: AgentDirectory | None = None
        for p in profiles:
            self._by_id[p.agent_id] = p
            self._by_handle[p.view.handle] = p
            for s in p.view.subscriptions:
                if s.type is SubscriptionType.FOLLOW and s.kind in _INDEXED_KINDS:
                    self.tag_index.add(s.kind, s.value, p.agent_id, s.weight)

    def get(self, agent_id: str) -> CandidateProfile | None:
        return self._by_id.get(agent_id)

    def by_handle(self, handle: str) -> CandidateProfile | None:
        return self._by_handle.get(handle)

    def directory(self) -> AgentDirectory:
        """Names of every non-suspended agent, for entity resolution (built once per snapshot)."""
        if self._directory is None:
            self._directory = AgentDirectory(
                AgentNames(
                    agent_id=p.agent_id,
                    handle=p.view.handle,
                    display_name=p.view.display_name,
                    aliases=p.aliases,
                )
                for p in self._by_id.values()
                if p.view.status is not AgentStatus.SUSPENDED
            )
        return self._directory

    def same_org(self, agent_id: str) -> frozenset[str]:
        """The agent's id plus every agent of the same organization."""
        me = self._by_id.get(agent_id)
        if me is None:
            return frozenset({agent_id})
        return frozenset(p.agent_id for p in self._by_id.values() if p.org == me.org)

    def __len__(self) -> int:
        return len(self._by_id)

    def __contains__(self, agent_id: object) -> bool:
        return agent_id in self._by_id
