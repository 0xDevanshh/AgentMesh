"""Embedder protocol: embed(texts) -> L2-normalized float32 matrix."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

Vector = npt.NDArray[np.float32]
Matrix = npt.NDArray[np.float32]


@runtime_checkable
class Embedder(Protocol):
    """Turns text into unit-length vectors so cosine similarity is a dot product."""

    @property
    def name(self) -> str:
        """Stable identifier of the embedding space (vectors from different names don't mix)."""
        ...

    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> Matrix:
        """Return shape (len(texts), dim), float32, each row L2-normalized."""
        ...


def l2_normalize(m: npt.NDArray[np.floating]) -> Matrix:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    out: Matrix = (m / norms).astype(np.float32)
    return out
