"""Download the ONNX export of all-MiniLM-L6-v2 for EMBEDDER=onnx (`make onnx-model`).

Fetches `model.onnx` and `tokenizer.json` from the model's Hugging Face repo, pinned to the same
revision the sentence-transformers embedder uses, and checks each file's SHA-256 so a changed
upstream file can't silently change the embedding space. Plain httpx: no huggingface_hub or
torch needed, so the Docker build can run it with the production requirements only.

    python -m scripts.fetch_onnx_model [target_dir]   # default: ONNX_MODEL_DIR from settings
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import httpx

REPO = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
FILES = {
    # target name: (path in the repo, sha256)
    "model.onnx": (
        "onnx/model.onnx",
        "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    ),
    "tokenizer.json": (
        "tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for name, (repo_path, expected) in FILES.items():
            dest = target / name
            if dest.is_file() and sha256(dest) == expected:
                print(f"{name}: present, checksum ok")
                continue
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{repo_path}"
            tmp = dest.with_suffix(dest.suffix + ".part")
            with client.stream("GET", url) as resp, tmp.open("wb") as fh:
                resp.raise_for_status()
                for chunk in resp.iter_bytes(1 << 20):
                    fh.write(chunk)
            actual = sha256(tmp)
            if actual != expected:
                tmp.unlink()
                raise SystemExit(f"{name}: checksum mismatch ({actual} != {expected})")
            tmp.replace(dest)
            print(f"{name}: downloaded ({dest.stat().st_size / 1e6:.1f} MB), checksum ok")


def main() -> None:
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
    else:
        from app.config import get_settings

        target = get_settings().onnx_model_dir
    fetch(target)


if __name__ == "__main__":
    main()
