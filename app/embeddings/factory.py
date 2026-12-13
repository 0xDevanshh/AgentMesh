"""Select an Embedder from settings (EMBEDDER=sentence_transformers | onnx | hashing)."""

from __future__ import annotations

from app.config import Settings
from app.embeddings.base import Embedder
from app.embeddings.hashing import HashingEmbedder
from app.embeddings.onnx_embedder import OnnxEmbedder
from app.embeddings.sentence_transformer import SentenceTransformerEmbedder


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hashing":
        return HashingEmbedder(dim=settings.embedding_dim)
    if settings.embedder == "onnx":
        return OnnxEmbedder(
            settings.embedding_model,
            settings.onnx_model_dir,
            dim=settings.embedding_dim,
            threads=settings.onnx_threads,
        )
    return SentenceTransformerEmbedder(settings.embedding_model, dim=settings.embedding_dim)
