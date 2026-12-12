"""Deterministic hashing-trick embedder for tests (no model download).

Captures lexical overlap only (unigrams + bigrams), not meaning. Use for tests and as an
offline fallback via EMBEDDER=hashing; routing quality will be much worse than MiniLM.
"""

from __future__ import annotations

import hashlib
import re
from itertools import pairwise

import numpy as np

from app.embeddings.base import Matrix, l2_normalize

_TOKEN = re.compile(r"[a-z0-9₹]+")


class HashingEmbedder:
    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def name(self) -> str:
        return f"hashing-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _features(self, text: str) -> list[str]:
        tokens = _TOKEN.findall(text.lower())
        return tokens + [f"{a}_{b}" for a, b in pairwise(tokens)]

    def embed(self, texts: list[str]) -> Matrix:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
                sign = 1.0 if (h >> 63) & 1 else -1.0
                out[row, h % self._dim] += sign
        return l2_normalize(out)
