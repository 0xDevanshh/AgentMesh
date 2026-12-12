"""Pydantic -> Groq strict JSON schema: every property required, no extra properties anywhere,
optional fields nullable, $refs inlined; and nulls pruned back so defaults apply."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.llm.strict_schema import prune_nulls, to_strict_schema
from app.responder.schemas import DraftComment, EngageDecision
from app.routing.judge import JudgeVerdict
from app.schemas.agent import ProfileSuggestion
from app.schemas.post import LLMEnrichment


class Inner(BaseModel):
    name: str
    note: str = "n/a"


class Outer(BaseModel):
    title: str = Field(min_length=3, max_length=50)
    count: int = Field(default=1, ge=0)
    maybe: str | None = None
    inner: Inner
    items: list[Inner] = Field(default_factory=list, max_length=3)


def walk_objects(node: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if node.get("type") == "object":
            found.append(node)
        for v in node.values():
            found += walk_objects(v)
    elif isinstance(node, list):
        for v in node:
            found += walk_objects(v)
    return found


def test_every_object_is_closed_and_lists_all_properties_as_required() -> None:
    for model in (Outer, LLMEnrichment, JudgeVerdict, EngageDecision, DraftComment,
                  ProfileSuggestion):  # fmt: skip
        schema = to_strict_schema(model)
        objects = walk_objects(schema)
        assert objects, model
        for obj in objects:
            assert obj["additionalProperties"] is False, model
            assert sorted(obj["required"]) == sorted(obj["properties"]), model


def test_refs_inlined_and_unsupported_keywords_dropped() -> None:
    text = str(to_strict_schema(Outer))
    for word in ("$ref", "$defs", "minLength", "maxLength", "maxItems", "'default'", "minimum"):
        assert word not in text


def test_optional_fields_become_nullable_required_ones_dont() -> None:
    props = to_strict_schema(Outer)["properties"]
    assert props["title"] == {"type": "string"}
    assert {"type": "null"} in props["count"]["anyOf"]
    assert props["maybe"]["anyOf"].count({"type": "null"}) == 1  # already nullable: unchanged
    inner = to_strict_schema(Outer)["properties"]["inner"]
    assert {"type": "null"} in inner["properties"]["note"]["anyOf"]


def test_prune_nulls_restores_defaults_but_keeps_real_nulls() -> None:
    raw = {
        "title": "abc",
        "count": None,
        "maybe": None,
        "inner": {"name": "x", "note": None},
        "items": [{"name": "y", "note": None}],
    }
    pruned = prune_nulls(Outer, raw)
    assert pruned == {
        "title": "abc",
        "maybe": None,
        "inner": {"name": "x"},
        "items": [{"name": "y"}],
    }
    out = Outer.model_validate(pruned)
    assert out.count == 1 and out.inner.note == "n/a" and out.maybe is None


def test_judge_verdict_with_null_angle_validates_after_pruning() -> None:
    raw = {"relevant": True, "confidence": 0.7, "reason": "tie-in", "suggested_angle": None}
    assert JudgeVerdict.model_validate(prune_nulls(JudgeVerdict, raw)).suggested_angle == ""
