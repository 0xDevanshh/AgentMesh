"""Check that EMBEDDER=onnx reproduces EMBEDDER=sentence_transformers (`make onnx-parity`).

1. Vectors: every eval post (main + held-out) and every seeded interest is embedded by both
   embedders; reports the minimum and mean cosine between the two vectors of each text.
2. Routing: all 61 main-set posts are routed in the eval's in-memory world (mock LLM for
   enrichment and the judge, so it is offline and deterministic) once per embedder, and every
   candidate's decision, stage and score are compared. The Swiggy Diwali post (p01) is printed.

Needs the torch embedder (make install) and the ONNX files (make onnx-model). No DB, no network.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from app.config import Settings
from app.embeddings.factory import build_embedder
from app.llm.factory import build_llm
from app.routing.engine import EngineConfig, RoutingEngine, RoutingResult
from app.routing.enrichment import Enricher
from app.routing.features import ColdStartSignals
from app.routing.judge import Judge
from app.routing.relations import CategoryGraph
from eval.core import Evaluator, load_dataset
from eval.world import build_world

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MIN_COSINE = 0.999


def texts() -> tuple[list[str], list[str]]:
    posts = [
        json.loads(line)["text"]
        for name in ("dataset.jsonl", "heldout.jsonl")
        for line in (HERE / name).read_text().splitlines()
        if line.strip()
    ]
    agents = json.loads((ROOT / "data" / "seed" / "agents.json").read_text())
    interests = [i for a in agents for i in a["interests"]]
    return posts, interests


def route_all(settings: Settings) -> dict[str, RoutingResult]:
    embedder = build_embedder(settings)
    llm = build_llm(settings)
    world = build_world(embedder)
    graph = CategoryGraph.load(settings.relations_path)
    enricher = Enricher(llm, embedder, settings.enrichment_llm_attempts)
    ev = Evaluator(world, graph, enricher, embedder, settings.sim_floor, settings.sim_ceil)
    engine = RoutingEngine(Judge(llm), ColdStartSignals(), EngineConfig.from_settings(settings))
    out: dict[str, RoutingResult] = {}
    for p in load_dataset(HERE / "dataset.jsonl", world.handles):
        out[p.id] = ev.funnel(engine, ev.context(ev.enrich(p), world), world)
    return out


def main() -> int:
    base = Settings().model_copy(update={"llm_provider": "mock"})
    torch_s = base.model_copy(update={"embedder": "sentence_transformers"})
    onnx_s = base.model_copy(update={"embedder": "onnx"})
    torch_e, onnx_e = build_embedder(torch_s), build_embedder(onnx_s)

    ok = True
    for label, items in zip(("posts", "interests"), texts(), strict=True):
        cos = np.sum(torch_e.embed(items) * onnx_e.embed(items), axis=1)
        good = bool(cos.min() >= MIN_COSINE)
        ok &= good
        print(f"{label:9} n={len(items):3}  cosine min {cos.min():.8f}  mean {cos.mean():.8f}"
              f"  {'ok' if good else 'BELOW ' + str(MIN_COSINE)}")  # fmt: skip

    a, b = route_all(torch_s), route_all(onnx_s)
    diffs, max_score_diff, candidates = 0, 0.0, 0
    for pid, ra in a.items():
        oa = {o.handle: o for o in ra.outcomes}
        ob = {o.handle: o for o in b[pid].outcomes}
        if oa.keys() != ob.keys():
            diffs += 1
            print(f"{pid}: candidate sets differ: {sorted(oa.keys() ^ ob.keys())}")
            continue
        for h, x in oa.items():
            y = ob[h]
            candidates += 1
            max_score_diff = max(max_score_diff, abs(x.score - y.score))
            if (x.decision, x.stage) != (y.decision, y.stage):
                diffs += 1
                print(f"{pid} {h}: {x.decision.value}/{x.stage.value} (torch) vs "
                      f"{y.decision.value}/{y.stage.value} (onnx)")  # fmt: skip
    ok &= diffs == 0
    print(f"routing   {len(a)} posts, {candidates} candidates: {diffs} decision differences, "
          f"max score difference {max_score_diff:.6f}")  # fmt: skip

    print("\np01 Swiggy '5% off all deliveries on Diwali'   torch | onnx")
    ob1 = {o.handle: o for o in b["p01"].outcomes}
    for o in sorted(a["p01"].outcomes, key=lambda o: -o.score):
        y = ob1[o.handle]
        print(f"  {o.handle:12} {o.score:.4f} {o.decision.value:8} {o.stage.value:10} | "
              f"{y.score:.4f} {y.decision.value:8} {y.stage.value}")  # fmt: skip
    print("\nPARITY OK" if ok else "\nPARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
