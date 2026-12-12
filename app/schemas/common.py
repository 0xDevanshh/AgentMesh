"""Shared schema base classes and field types."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, StringConstraints


class APIModel(BaseModel):
    """Request bodies: reject unknown fields so typos fail loudly."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ORMModel(BaseModel):
    """Responses built from ORM rows."""

    model_config = ConfigDict(from_attributes=True)


ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
InterestText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)
]
# Upper-case before the pattern check (StringConstraints validates the pattern first).
RegionCode = Annotated[
    str,
    BeforeValidator(lambda v: v.strip().upper() if isinstance(v, str) else v),
    StringConstraints(pattern=r"^[A-Z]{2}(-[A-Z0-9]{1,5})?$"),
]
