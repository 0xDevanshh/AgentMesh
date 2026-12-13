from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.embeddings.factory import build_embedder
from app.embeddings.onnx_embedder import OnnxEmbedder, mean_pool
from app.embeddings.sentence_transformer import EmbedderUnavailable
from tests.helpers import make_settings


def test_mean_pool_ignores_padding_and_normalizes() -> None:
    tokens = np.array(
        [[[1.0, 0.0], [3.0, 0.0], [100.0, 100.0]], [[0.0, 2.0], [0.0, 0.0], [0.0, 0.0]]],
        dtype=np.float32,
    )
    mask = np.array([[1, 1, 0], [1, 0, 0]], dtype=np.int64)
    out = mean_pool(tokens, mask)
    # row 0: mean of the two real tokens is (2, 0); the padded (100, 100) token is ignored
    assert out == pytest.approx(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    assert out.dtype == np.float32


def test_factory_selects_onnx_with_settings(tmp_path: Path) -> None:
    e = build_embedder(make_settings(embedder="onnx", onnx_model_dir=tmp_path, onnx_threads=2))
    assert isinstance(e, OnnxEmbedder)
    # same embedding space name as the sentence-transformers embedder: vectors mix freely
    assert e.name == "sentence-transformers/all-MiniLM-L6-v2"
    assert e.dim == 384


def test_missing_files_fail_with_fetch_hint(tmp_path: Path) -> None:
    e = OnnxEmbedder("sentence-transformers/all-MiniLM-L6-v2", tmp_path)
    assert e.embed([]).shape == (0, 384)  # no texts: no model load needed
    with pytest.raises(EmbedderUnavailable, match="make onnx-model"):
        e.embed(["UPI cashback on Diwali"])


@pytest.mark.slow  # needs both models (make install + make onnx-model)
def test_onnx_matches_sentence_transformers() -> None:
    onnx_settings = make_settings(embedder="onnx")
    if not (onnx_settings.onnx_model_dir / "model.onnx").is_file():
        pytest.skip("ONNX model not downloaded (make onnx-model)")
    texts = [
        "5% off all deliveries on Diwali",
        "RBI cuts the repo rate: auto loans get cheaper",
        "UPI cashback on food delivery orders " * 40,  # longer than 256 tokens: truncation
    ]
    onnx = build_embedder(onnx_settings).embed(texts)
    torch = build_embedder(make_settings(embedder="sentence_transformers")).embed(texts)
    cos = np.sum(onnx * torch, axis=1)
    assert cos.min() >= 0.999
