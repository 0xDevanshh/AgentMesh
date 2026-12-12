"""Category relationship graph: complementarity edges between taxonomy categories.

Embedding similarity finds same-topic agents (often competitors). The valuable matches are
partners: a merchant's offer matters to payment apps and card issuers that can stack an offer on
it. `data/taxonomy_relations.yaml` encodes those relations; `CategoryGraph.expand` turns a post's
direct categories into direct + derived categories (one hop, direct always wins).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.enums import Intent, Relation
from app.feedback.edges import edge_key
from app.routing.taxonomy import is_category

_TEMPLATE_FIELDS = {"from": "x", "to": "y", "intent": "z"}


class RelationsError(ValueError):
    """The relations file is missing or invalid (raised at startup)."""


class RelationEdge(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    from_category: str
    intents: list[Intent] | Literal["any"]
    to_category: str
    weight: float = Field(gt=0, le=1)
    relation: Relation
    explanation: str = Field(min_length=5, max_length=200)

    @field_validator("from_category", "to_category")
    @classmethod
    def _known_category(cls, v: str) -> str:
        if not is_category(v):
            raise ValueError(f"unknown taxonomy category {v!r}")
        return v

    @field_validator("explanation")
    @classmethod
    def _valid_template(cls, v: str) -> str:
        try:
            v.format(**_TEMPLATE_FIELDS)
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"bad template {v!r}: use only {{from}}, {{to}}, {{intent}}") from exc
        return v

    @property
    def key(self) -> str:
        return edge_key(self.from_category, self.to_category, self.relation.value)

    @model_validator(mode="after")
    def _no_self_loop(self) -> RelationEdge:
        if self.from_category == self.to_category:
            raise ValueError(f"self-loop on {self.from_category}")
        if isinstance(self.intents, list) and not self.intents:
            raise ValueError("intents must be a non-empty list or 'any'")
        return self

    def applies_to(self, intent: str | None) -> bool:
        if self.intents == "any":
            return True
        return intent is not None and intent in self.intents

    def explain(self, intent: str | None) -> str:
        return self.explanation.format(
            **{
                "from": self.from_category,
                "to": self.to_category,
                "intent": (intent or "post").replace("_", " "),
            }
        )


class RelationsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1]
    edges: list[RelationEdge] = Field(min_length=1)

    @model_validator(mode="after")
    def _no_duplicates(self) -> RelationsFile:
        seen: dict[tuple[str, str, str], int] = {}
        for i, e in enumerate(self.edges):
            intents = ["any"] if e.intents == "any" else [x.value for x in e.intents]
            for intent in intents:
                key = (e.from_category, e.to_category, intent)
                if key in seen:
                    raise ValueError(f"edges {seen[key]} and {i} both map {key}")
                seen[key] = i
        return self


@dataclass(frozen=True)
class ExpandedCategory:
    """A post category: direct (from enrichment) or derived through one graph edge."""

    name: str
    confidence: float
    derived: bool = False
    relation: Relation | None = None
    via: str | None = None  # the direct category the edge starts from
    edge_weight: float | None = None  # effective weight used (configured x multiplier)
    explanation: str | None = None
    configured_weight: float | None = None
    multiplier: float | None = None
    # Every edge that reaches this derived category, strongest first, as (source category,
    # relation, confidence). The fields above describe the strongest one (used for scoring);
    # qualification looks at all of them (an occasion path must not hide a partner path).
    paths: tuple[tuple[str, str, float], ...] = ()
    # The author's own product (app/routing/corrections.py): describes the post, but derives
    # nothing and is not matched by followers (they are the author's competitors, not partners).
    author_owned: bool = False

    @property
    def vias(self) -> tuple[str, ...]:
        """Source categories of every path (direct categories: none)."""
        return tuple(v for v, _, _ in self.paths) or ((self.via,) if self.via else ())

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "confidence": round(self.confidence, 3),
            "derived": self.derived,
            "relation": self.relation.value if self.relation else None,
            "via": self.via,
            "edge_weight": self.edge_weight,
            "explanation": self.explanation,
            "configured_weight": self.configured_weight,
            "multiplier": self.multiplier,
            "author_owned": self.author_owned,
            "paths": [
                {"via": v, "relation": r, "confidence": round(c, 3)} for v, r, c in self.paths
            ],
        }


class CategoryGraph:
    def __init__(self, edges: list[RelationEdge]) -> None:
        self._by_from: dict[str, list[RelationEdge]] = {}
        for e in edges:
            self._by_from.setdefault(e.from_category, []).append(e)
        self.edges: tuple[RelationEdge, ...] = tuple(edges)

    @classmethod
    def load(cls, path: str | Path) -> CategoryGraph:
        p = Path(path)
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise RelationsError(f"relations file not found: {p}") from exc
        except yaml.YAMLError as exc:
            raise RelationsError(f"relations file {p} is not valid YAML: {exc}") from exc
        try:
            parsed = RelationsFile.model_validate(raw)
        except ValidationError as exc:
            raise RelationsError(f"relations file {p} is invalid:\n{exc}") from exc
        return cls(parsed.edges)

    def expand(
        self,
        direct: Mapping[str, float],
        intent: str | None,
        multipliers: Mapping[str, float] | None = None,
        no_expand: frozenset[str] = frozenset(),
    ) -> list[ExpandedCategory]:
        """Direct categories, then derived ones (confidence = source x effective weight), best
        first. Effective weight = configured weight x the edge's learned multiplier (default
        1.0; app/feedback/edges.py), capped at 1. Categories in `no_expand` stay direct but
        derive nothing (the author's own product: app/routing/corrections.py)."""
        mult = multipliers or {}
        out = [
            ExpandedCategory(name, conf, author_owned=name in no_expand)
            for name, conf in sorted(direct.items(), key=lambda kv: -kv[1])
        ]
        derived: dict[str, ExpandedCategory] = {}
        paths: dict[str, list[tuple[str, str, float]]] = {}
        for src, conf in direct.items():
            if src in no_expand:
                continue
            for edge in self._by_from.get(src, ()):
                if edge.to_category in direct or not edge.applies_to(intent):
                    continue  # a direct category always wins over a derived one
                m = mult.get(edge.key, 1.0)
                weight = min(1.0, edge.weight * m)
                cand = ExpandedCategory(
                    name=edge.to_category,
                    confidence=conf * weight,
                    derived=True,
                    relation=edge.relation,
                    via=src,
                    edge_weight=round(weight, 4),
                    explanation=edge.explain(intent),
                    configured_weight=edge.weight,
                    multiplier=m,
                )
                paths.setdefault(edge.to_category, []).append(
                    (src, edge.relation.value, cand.confidence)
                )
                best = derived.get(edge.to_category)
                if best is None or cand.confidence > best.confidence:
                    derived[edge.to_category] = cand
        for name, cat in derived.items():
            ranked = sorted(paths[name], key=lambda p: (-p[2], p[0]))
            derived[name] = replace(cat, paths=tuple(ranked))
        out.extend(sorted(derived.values(), key=lambda c: (-c.confidence, c.name)))
        return out
