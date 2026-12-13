"""Offline routing evaluation (`make eval`): five strategies on the labeled set, real LLM.

Uses Groq (LLM_PROVIDER=groq, GROQ_API_KEY from .env) at temperature 0 for every LLM step:
the combined enrichment + moderation call (once per post, shared by every strategy) and the
batched judge. Every response is cached in eval/cache/ (see eval/llm_cache.py): re-runs make no
calls and an interrupted run resumes. `--mock` runs the same thing with the deterministic mock
LLM (no key, no network); its results go to eval/results_mock.json and are not the reported ones.

Cold start (no learned priors) for strategies 1-5; a warm run of strategy 5 loads the priors a
fresh `make simulate` seed learned (eval/warm_priors.json, see scripts/sim_export.py).
Writes eval/results.json and eval/RESULTS.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from app.config import Settings
from app.embeddings.factory import build_embedder
from app.enums import PostType, SubscriptionKind
from app.feedback.edges import EdgeConfig, multipliers
from app.feedback.priors import Evidence
from app.feedback.signals import StatsSignals, beta_config
from app.llm.base import LLMError, LLMRequest, LLMTier, T
from app.llm.factory import build_llm
from app.llm.rate_limit import estimate_tokens
from app.routing.engine import EngineConfig, RoutingEngine
from app.routing.enrichment import Enricher
from app.routing.features import ColdStartSignals
from app.routing.judge import Judge
from app.routing.relations import CategoryGraph
from app.routing.rules_enricher import EnrichmentInput
from eval import heldout
from eval.core import EVAL_NOW, Evaluator, load_dataset, no_judge, notified, outcome_row, timed
from eval.judge_cache import PairCachedJudge
from eval.llm_cache import CachingLLM, EvalAbort
from eval.report import write_report
from eval.world import World, build_world

HERE = Path(__file__).resolve().parent
# Measured averages per call (enrichment now includes moderation), for the cost / time plan.
EST_TOKENS = {"enrich_post": 2300, "judge_relevance": 2000}


def warm_inputs(path: Path, settings: Settings) -> tuple[StatsSignals, dict[str, float],
                                                          dict[str, float], str]:  # fmt: skip
    raw = json.loads(path.read_text())
    signals = StatsSignals(beta_config(settings))
    edges: dict[str, Evidence] = {}
    for r in raw["stats"]:
        if r["kind"] == "edge":
            edges[r["key"]] = Evidence(r["alpha"], r["beta"])
        else:
            signals.add(r["kind"], r["subject"], r["key"], r["alpha"], r["beta"], r["wn"])
    mult = multipliers(edges, EdgeConfig(min_outcomes=settings.edge_min_outcomes))
    return signals, dict(raw["offsets"]), mult, str(raw.get("note", ""))


def plan(ev: Evaluator, enricher: Enricher, llm: CachingLLM, posts: list[Any], world: World,
         settings: Settings, warm: bool) -> None:  # fmt: skip
    todo = 0
    for p in posts:
        a = world.profile(p.author)
        inp = EnrichmentInput(text=p.text, now=EVAL_NOW, post_type=PostType(p.type),
                              author_handle=a.view.handle, author_display_name=a.view.display_name,
                              author_description=a.description,
                              author_categories=tuple(a.follows(SubscriptionKind.CATEGORY)),
                              directory=world.catalog.directory())  # fmt: skip
        todo += not llm.has(enricher._request(inp))
    judges = len(posts) * (2 if warm else 1)
    tokens = todo * EST_TOKENS["enrich_post"] + judges * EST_TOKENS["judge_relevance"]
    cost = tokens * (0.8 * settings.groq_price_fast_in + 0.2 * settings.groq_price_fast_out) / 1e6
    minutes = tokens / settings.groq_tpm_fast
    print(f"plan: {len(posts)} posts; {todo} enrichment calls not cached; at most {judges} "
          f"judge calls (1 per post with a gray band{', cold + warm' if warm else ''}; cached "
          f"ones are free)\n      estimate <= {tokens:,} tokens, <= ${cost:.3f}, <= "
          f"{minutes:.0f} min at {settings.groq_tpm_fast:,} tokens/min (fast model). The free "
          "tier also caps tokens per DAY; if Groq refuses, the run stops and resumes from the "
          "cache next time.")  # fmt: skip


class PlanLLM:
    """Dry run: serves cached responses, refuses (and counts) every call that would hit Groq.

    The refusal is an LLMError, so the funnel takes its normal fallback and the run continues:
    the count of refused judge calls is exact (whether a post has a judge band does not depend on
    any judge answer). Nothing is written."""

    def __init__(self, inner: CachingLLM) -> None:
        self._inner = inner
        self.needed: list[tuple[str, int]] = []  # (task:phase, estimated tokens)

    @property
    def provider(self) -> str:
        return self._inner.provider

    def model_for(self, tier: LLMTier) -> str:
        return self._inner.model_for(tier)

    def complete(self, request: LLMRequest[T]) -> T:
        if self._inner.has(request):
            return self._inner.complete(request)
        chars = len(request.system) + len(request.user)
        phase = self._inner.tag.split(":", 1)[-1]
        est = estimate_tokens(chars, request.max_tokens or 1024)
        self.needed.append((f"{request.task}:{phase}", est))
        raise LLMError("plan only: not cached")


# Measured on the first full Groq run: actual tokens per judge call averaged 0.78 of the
# pre-send estimate (prompt chars / 4 + max output), which reserves the whole output budget.
TYPICAL_OVER_ESTIMATE = 0.78


def report_plan(needed: list[tuple[str, int]]) -> None:
    by_phase: dict[str, list[int]] = {}
    for key, est in needed:
        by_phase.setdefault(key, []).append(est)
    print(f"\nplan (exact call count, nothing sent): {len(needed)} uncached calls")
    for key, ests in sorted(by_phase.items()):
        upper = sum(ests)
        typical = upper * TYPICAL_OVER_ESTIMATE
        print(f"      {key:<28} {len(ests):>3} calls  ~{typical:>9,.0f} tokens typical, "
              f"<= {upper:,} upper bound")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--mock", action="store_true", help="mock LLM (no key, no network)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N posts (debugging)")
    ap.add_argument("--no-warm", action="store_true", help="skip the warm-start run")
    ap.add_argument(
        "--plan",
        action="store_true",
        help="dry run: count the uncached LLM calls exactly, send nothing",
    )
    ap.add_argument(
        "--cached-only",
        action="store_true",
        help="write results from the cache only (no Groq calls); posts whose judge verdicts "
        "are not cached yet are marked pending for strategy 5",
    )
    ap.add_argument(
        "--heldout",
        action="store_true",
        help="run on eval/heldout.jsonl (cold only) and write its own section of RESULTS.md",
    )
    args = ap.parse_args()
    if args.heldout:
        args.no_warm = True
    env = Settings()
    if not args.mock and (env.groq_api_key is None or not env.groq_api_key.get_secret_value()):
        raise SystemExit(
            "GROQ_API_KEY is not set (.env). `make eval` uses Groq; "
            "run `python -m eval.run_eval --mock` to try it without a key."
        )
    settings = env.model_copy(update={
        "llm_provider": "mock" if args.mock else "groq",
        "llm_temperature": 0.0,
        "llm_rate_limit_max_wait_seconds": 180.0,  # wait out per-minute limits, never fall back
    })  # fmt: skip
    cache = HERE / ("cache" if not args.mock else ".cache_mock")
    caching = CachingLLM(build_llm(settings), cache)
    llm: Any = PlanLLM(caching) if args.plan or args.cached_only else caching
    embedder = build_embedder(settings)
    world = build_world(embedder)
    graph = CategoryGraph.load(settings.relations_path)
    enricher = Enricher(llm, embedder, settings.enrichment_llm_attempts)
    ev = Evaluator(world, graph, enricher, embedder, settings.sim_floor, settings.sim_ceil)
    cfg = EngineConfig.from_settings(settings)
    s4 = RoutingEngine(Judge(llm), ColdStartSignals(), no_judge(cfg))
    # verdicts cached per (prompt, model, post, agent); call usage recorded in `caching.ledger`
    judge = PairCachedJudge(llm, cache, plan=args.plan, ledger=caching)
    s5 = RoutingEngine(judge, ColdStartSignals(), cfg)
    warm_path = HERE / "warm_priors.json"
    warm = not args.no_warm and warm_path.exists()
    if warm:
        signals, offsets, edge_mult, note = warm_inputs(warm_path, settings)
        s5w, world_w = RoutingEngine(judge, signals, cfg), world.with_offsets(offsets)
    data = "heldout.jsonl" if args.heldout else "dataset.jsonl"
    posts = load_dataset(HERE / data, world.handles)[: args.limit or None]
    # the held-out set has one label version (v2 policy): it stands in for v1 too
    v1_path = HERE / (data if args.heldout else "dataset_v1.jsonl")
    v1 = {p.id: dict(p.labels) for p in load_dataset(v1_path, world.handles)}
    plan(ev, enricher, caching, posts, world, settings, warm)

    rows: list[dict[str, Any]] = []
    t0 = time.monotonic()
    try:
        for n, p in enumerate(posts, 1):
            caching.tag = f"{p.id}:enrich"
            e = ev.enrich(p)
            ctx = ev.context(e, world)
            sims, ms1 = timed(ev.embedding_scores, e)
            s2set, ms2 = timed(ev.tag_matches, ctx, False)
            s3set, ms3 = timed(ev.tag_matches, ctx, True)
            r4 = ev.funnel(s4, ctx, world)
            caching.tag = f"{p.id}:judge"
            refused = len(llm.needed) if isinstance(llm, PlanLLM) else 0
            r5 = ev.funnel(s5, ctx, world)
            row = record(p, e, ctx, sims, s2set, s3set, r4, r5, (ms1, ms2, ms3))
            # strategy 5 not judged yet for this post (cached-only run): excluded from s5 metrics
            row["pending"] = isinstance(llm, PlanLLM) and len(llm.needed) > refused
            row["labels_v1"] = v1[p.id]
            if warm:
                caching.tag = f"{p.id}:judge_warm"
                rw = ev.funnel(s5w, ev.context(e, world_w, edge_mult), world_w)
                row["warm"] = funnel_row(rw, world.handles)
            row["enrich_ms"] = sum(
                x.latency_ms for x in caching.ledger if x.tag == f"{p.id}:enrich"
            )
            rows.append(row)
            led = caching.ledger
            fresh = [x for x in led if not x.cached]
            wait_s = sum(x.wait_ms for x in fresh) / 1000
            print(f"\r[{n}/{len(posts)}] {p.id}  calls made {len(fresh)}, cache hits "
                  f"{len(led) - len(fresh)}, rate-limit wait {wait_s:.0f} s, "
                  f"{time.monotonic() - t0:.0f} s elapsed", end="", flush=True)  # fmt: skip
    except EvalAbort as exc:
        print(f"\nstopped: {exc}\nNothing was mixed into the results. Re-run `make eval` to "
              "resume from the cache.")  # fmt: skip
        sys.exit(2)
    print()
    if args.plan:
        report_plan(llm.needed)
        print(f"      judge pairs: {judge.pair_hits} answered from the per-pair cache, "
              f"{judge.pair_misses} need the judge")  # fmt: skip
        return
    out = {
        "provider": settings.llm_provider,
        "models": {"fast": llm.model_for(LLMTier.FAST)},
        "temperature": 0.0,
        "warm_note": note if warm else None,
        "settings": {"notify": settings.notify_threshold, "drop": settings.drop_threshold,
                     "sim_floor": settings.sim_floor, "sim_ceil": settings.sim_ceil},
        "posts": rows,
        "ledger": caching.ledger_dicts(),
    }  # fmt: skip
    name = "results.json" if not args.mock else "results_mock.json"
    if args.heldout:
        name = "results_heldout.json" if not args.mock else "results_heldout_mock.json"
    (HERE / name).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str) + "\n")
    if args.heldout:
        if args.mock:
            print(f"-> {HERE / name} (mock: RESULTS.md not touched)")
            return
        block = heldout.result_block(out, heldout.main_metrics(HERE))
        print(f"held-out section written -> {heldout.write(HERE, block)}")
        return
    print(write_report(out, HERE, mock=args.mock))


def funnel_row(r: Any, handles: tuple[str, ...]) -> dict[str, Any]:
    lat = r.metrics["latency_ms"]
    return {
        "notified": sorted(notified(r)),
        "agents": {h: outcome_row(r, h) for h in handles},
        "judge_calls": r.metrics["judge_calls"],
        "judged": r.metrics["judged"],
        "explored": r.metrics["explored"],
        "latency_ms": lat["engine_excl_llm"],
        "judge_ms": lat["judge_llm"],
    }


def record(p: Any, e: Any, ctx: Any, sims: dict[str, float], s2: set[str], s3: set[str],
           r4: Any, r5: Any, ms: tuple[float, float, float]) -> dict[str, Any]:  # fmt: skip
    out = e.outcome
    return {
        "id": p.id, "author": p.author, "type": p.type, "text": p.text, "tags": list(p.tags),
        "mentions": list(p.mentions), "labels": dict(p.labels), "why": dict(p.why),
        "enrichment": {
            "path": out.path.value, "fallback_reason": out.fallback_reason,
            "llm_attempts": out.llm_attempts, "intent": out.data.intent.value
            if out.data.intent else None,
            "summary": out.data.summary,
            "categories": [c.as_dict() for c in ctx.categories],
            "category_sources": out.category_sources,
            "entities": [x.model_dump(mode="json") for x in out.data.entities],
            "moderation": out.moderation.model_dump(mode="json") if out.moderation else None,
            "rule_hits": e.rule_hits,
        },
        "s1": {"scores": {h: round(s, 4) for h, s in sims.items()}, "latency_ms": ms[0]},
        "s2": {"notified": sorted(s2), "latency_ms": ms[1]},
        "s3": {"notified": sorted(s3), "latency_ms": ms[2]},
        "s4": funnel_row(r4, tuple(p.labels)),
        "s5": funnel_row(r5, tuple(p.labels)),
    }  # fmt: skip


if __name__ == "__main__":
    main()
