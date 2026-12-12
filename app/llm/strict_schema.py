"""Pydantic model -> JSON schema for Groq's strict structured outputs, and back.

Groq's `response_format: {"type": "json_schema", "json_schema": {..., "strict": true}}` needs:
- every property listed in `required`;
- `"additionalProperties": false` on every object;
- optional fields written as a union with null;
- no `$ref` / `$defs` (we inline them) and none of the validation keywords strict mode
  doesn't support (lengths, ranges, patterns, defaults). Pydantic re-checks all of those after
  parsing, so dropping them from the schema loses nothing.

Because optional fields become "required but nullable", the model may send `null` for a field
whose Pydantic type isn't nullable (e.g. `suggested_angle: str = ""`). `prune_nulls` removes
those keys again so the field's default applies.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel

# Not supported (or not needed) in strict mode; Pydantic validates them after parsing.
_DROP = frozenset(
    {
        "default",
        "title",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minItems",
        "maxItems",
        "pattern",
        "format",
        "uniqueItems",
        "examples",
    }
)


def _resolve(node: Any, defs: dict[str, Any]) -> Any:
    """Inline every `$ref` (recursively); Pydantic's refs look like `#/$defs/Name`."""
    if isinstance(node, dict):
        if "$ref" in node:
            target = defs[node["$ref"].rsplit("/", 1)[-1]]
            merged = {**_resolve(target, defs), **{k: v for k, v in node.items() if k != "$ref"}}
            return _resolve(merged, defs)
        return {k: _resolve(v, defs) for k, v in node.items() if k != "$defs"}
    if isinstance(node, list):
        return [_resolve(v, defs) for v in node]
    return node


def inlined_schema(model: type[BaseModel]) -> dict[str, Any]:
    raw = model.model_json_schema()
    resolved: dict[str, Any] = _resolve(raw, raw.get("$defs", {}))
    return resolved


def _allows_null(node: dict[str, Any]) -> bool:
    if node.get("type") == "null":
        return True
    if isinstance(node.get("type"), list) and "null" in node["type"]:
        return True
    return any(_allows_null(o) for o in node.get("anyOf", []) if isinstance(o, dict))


def _nullable(node: dict[str, Any]) -> dict[str, Any]:
    if _allows_null(node):
        return node
    if "anyOf" in node:
        return {**node, "anyOf": [*node["anyOf"], {"type": "null"}]}
    description = node.get("description")
    inner = {k: v for k, v in node.items() if k != "description"}
    out: dict[str, Any] = {"anyOf": [inner, {"type": "null"}]}
    if description:
        out["description"] = description
    return out


def _strict(node: Any) -> Any:
    if isinstance(node, list):
        return [_strict(v) for v in node]
    if not isinstance(node, dict):
        return node
    # Keywords are filtered; the keys of `properties` are field names and are kept as they are
    # (a field may well be called "title" or "format").
    node = {
        k: ({n: _strict(s) for n, s in v.items()} if k == "properties" else _strict(v))
        for k, v in node.items()
        if k not in _DROP
    }
    if node.get("type") == "object" or "properties" in node:
        props: dict[str, Any] = node.get("properties", {})
        required = set(node.get("required", []))
        node["properties"] = {
            name: (sub if name in required else _nullable(sub)) for name, sub in props.items()
        }
        node["required"] = list(props)
        node["additionalProperties"] = False
        node["type"] = "object"
    return node


def to_strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The `schema` for Groq's strict json_schema response format."""
    return dict(_strict(copy.deepcopy(inlined_schema(model))))


def prune_nulls(model: type[BaseModel], data: Any) -> Any:
    """Drop `null`s the strict schema forced on optional, non-nullable fields."""
    return _prune(inlined_schema(model), data)


def _prune(schema: dict[str, Any], data: Any) -> Any:
    if isinstance(data, dict) and "properties" in schema:
        required = set(schema.get("required", []))
        out = {}
        for key, value in data.items():
            sub = schema["properties"].get(key, {})
            if value is None and key not in required and not _allows_null(sub):
                continue  # let the Pydantic default apply
            out[key] = _prune(_object_branch(sub), value)
        return out
    if isinstance(data, list) and isinstance(schema.get("items"), dict):
        return [_prune(_object_branch(schema["items"]), v) for v in data]
    return data


def _object_branch(node: dict[str, Any]) -> dict[str, Any]:
    """For `anyOf [X, null]`, the non-null branch (where nested properties live)."""
    for option in node.get("anyOf", []):
        if isinstance(option, dict) and option.get("type") != "null":
            return option
    return node
