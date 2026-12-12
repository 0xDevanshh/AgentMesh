from __future__ import annotations

import os

import numpy as np
import pytest

from app.embeddings.factory import build_embedder
from app.embeddings.hashing import HashingEmbedder
from app.embeddings.sentence_transformer import EmbedderUnavailable, SentenceTransformerEmbedder
from tests.helpers import make_settings


def test_hashing_is_deterministic_normalized_and_lexical() -> None:
    e = HashingEmbedder(dim=384)
    a, b, c = e.embed(["UPI cashback on Diwali", "UPI cashback on Diwali", "motorcycle launch"])
    assert np.array_equal(a, b)
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-6)
    assert float(a @ e.embed(["Diwali UPI cashback offer"])[0]) > float(a @ c)
    assert e.embed([]).shape == (0, 384)


def test_factory_selects_by_setting() -> None:
    assert isinstance(build_embedder(make_settings(embedder="hashing")), HashingEmbedder)
    assert isinstance(
        build_embedder(make_settings(embedder="sentence_transformers")), SentenceTransformerEmbedder
    )


@pytest.mark.slow  # loads MiniLM; runs with RUN_SLOW=1 / make test-all (tests/conftest.py)
def test_minilm_semantic_similarity() -> None:
    e = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    offer, upi, bike = e.embed(
        [
            "5% off all food deliveries on Diwali",
            "Extra UPI cashback on Diwali orders",
            "New 125cc motorcycle",
        ]
    )
    assert offer.shape == (384,)
    assert float(offer @ upi) > float(offer @ bike) + 0.2


def test_missing_model_offline_fails_with_install_hint(tmp_path: os.PathLike[str]) -> None:
    pytest.importorskip("sentence_transformers")
    emb = SentenceTransformerEmbedder(
        "sentence-transformers/all-MiniLM-L6-v2", cache_folder=str(tmp_path)
    )
    with pytest.raises(EmbedderUnavailable, match=r"make install"):
        emb.warm_up()
