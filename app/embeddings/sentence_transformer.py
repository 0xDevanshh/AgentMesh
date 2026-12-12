"""all-MiniLM-L6-v2 embedder (model loaded lazily, once).

The app runs with HF_HUB_OFFLINE=1, so the model must already be in the local Hugging Face
cache (`make install` / `make model` puts it there). A missing model fails with a clear message
instead of a network error deep inside huggingface_hub.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import numpy as np

from app.embeddings.base import Matrix, l2_normalize


class EmbedderUnavailable(RuntimeError):
    """The embedding model cannot be loaded (usually: not cached and running offline)."""


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, dim: int = 384, cache_folder: str | None = None) -> None:
        self._model_name = model_name
        self._dim = dim
        self._cache_folder = cache_folder
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    def _load(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._load_model()
        return self._model

    def _load_model(self) -> Any:
        from sentence_transformers import SentenceTransformer  # heavy import

        kwargs: dict[str, Any] = {"device": "cpu"}
        if self._cache_folder is not None:
            kwargs["cache_folder"] = self._cache_folder
        try:
            model = SentenceTransformer(self._model_name, **kwargs)
        except Exception as exc:
            offline = os.environ.get("HF_HUB_OFFLINE", "0") not in ("0", "", "false")
            hint = (
                "it is not in the local Hugging Face cache and HF_HUB_OFFLINE=1 is set"
                if offline
                else "it could not be downloaded"
            )
            raise EmbedderUnavailable(
                f"Embedding model {self._model_name!r} could not be loaded: {hint}. "
                "Run `make install` (or `make model`) to download it, "
                "or set EMBEDDER=hashing to run without it."
            ) from exc
        get_dim = getattr(model, "get_embedding_dimension", None) or (
            model.get_sentence_embedding_dimension  # sentence-transformers < 6
        )
        actual = get_dim()
        if actual != self._dim:
            raise EmbedderUnavailable(
                f"{self._model_name} has dim {actual}, but EMBEDDING_DIM={self._dim}"
            )
        return model

    def warm_up(self) -> None:
        """Load the model eagerly (startup) instead of on the first request."""
        self._load()

    def embed(self, texts: list[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vectors = self._load().encode(
            texts, batch_size=32, convert_to_numpy=True, normalize_embeddings=True
        )
        return l2_normalize(np.asarray(vectors, dtype=np.float32))
