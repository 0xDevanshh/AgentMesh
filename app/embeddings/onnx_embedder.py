"""all-MiniLM-L6-v2 through onnxruntime + tokenizers: the same vectors, no PyTorch at runtime.

Used where memory is tight (Render's free tier has 512 MB). It runs the model's official ONNX
export, pinned to the same revision the sentence-transformers embedder uses, and reproduces that
pipeline exactly: WordPiece tokenization truncated at 256 tokens (`max_seq_length` in the
model's sentence_bert_config.json), mean pooling over the attention mask (1_Pooling), then L2
normalization (2_Normalize). `make onnx-model` (scripts/fetch_onnx_model.py) puts the two files
it needs, `model.onnx` and `tokenizer.json`, into ONNX_MODEL_DIR; the Docker image bakes them in.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from app.embeddings.base import Matrix, l2_normalize
from app.embeddings.sentence_transformer import EmbedderUnavailable

MAX_SEQ_LENGTH = 256  # all-MiniLM-L6-v2 sentence_bert_config.json
BATCH_SIZE = 32


def mean_pool(
    token_embeddings: npt.NDArray[np.float32], attention_mask: npt.NDArray[np.int64]
) -> Matrix:
    """Average the token vectors of real (unpadded) tokens, as sentence-transformers does."""
    mask = attention_mask[..., None].astype(np.float32)
    summed = (token_embeddings * mask).sum(axis=1)
    counts = np.clip(mask.sum(axis=1), 1e-9, None)
    return l2_normalize(summed / counts)


class OnnxEmbedder:
    """Embedder backed by an ONNX Runtime session (model loaded lazily, once)."""

    def __init__(self, model_name: str, model_dir: Path, dim: int = 384, threads: int = 1) -> None:
        self._model_name = model_name
        self._model_dir = model_dir
        self._dim = dim
        self._threads = threads
        self._session: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        # Same embedding space as the sentence-transformers embedder: vectors mix freely.
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    def _load(self) -> tuple[Any, Any]:
        if self._session is None:
            with self._lock:
                if self._session is None:
                    self._tokenizer, self._session = self._load_model()
        return self._tokenizer, self._session

    def _load_model(self) -> tuple[Any, Any]:
        model_path = self._model_dir / "model.onnx"
        tokenizer_path = self._model_dir / "tokenizer.json"
        missing = [p.name for p in (model_path, tokenizer_path) if not p.is_file()]
        if missing:
            raise EmbedderUnavailable(
                f"ONNX embedder files missing in {self._model_dir}: {', '.join(missing)}. "
                "Run `make onnx-model` to download them, or set EMBEDDER=sentence_transformers."
            )
        import onnxruntime as ort  # imported lazily: only the onnx embedder needs it
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.enable_truncation(max_length=MAX_SEQ_LENGTH)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        options = ort.SessionOptions()
        options.intra_op_num_threads = self._threads
        options.inter_op_num_threads = 1
        # The arena keeps peak buffers allocated for the life of the process; on a 512 MB box
        # we would rather pay a little speed and give the memory back after each batch.
        options.enable_cpu_mem_arena = False
        session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        return tokenizer, session

    def warm_up(self) -> None:
        """Load the model eagerly (startup) instead of on the first request."""
        self._load()

    def embed(self, texts: list[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        tokenizer, session = self._load()
        input_names = {i.name for i in session.get_inputs()}
        out: list[Matrix] = []
        for start in range(0, len(texts), BATCH_SIZE):
            encodings = tokenizer.encode_batch(texts[start : start + BATCH_SIZE])
            ids = np.array([e.ids for e in encodings], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
            token_embeddings = session.run(None, feeds)[0]
            out.append(mean_pool(token_embeddings, mask))
        result = np.vstack(out)
        if result.shape[1] != self._dim:
            raise EmbedderUnavailable(
                f"{self._model_name} (onnx) has dim {result.shape[1]}, "
                f"but EMBEDDING_DIM={self._dim}"
            )
        return result
