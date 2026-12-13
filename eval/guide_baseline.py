"""Strategy R: the pipeline from Asama's engineering guide, run on the same labeled posts.

    hard filters (author, suspended, blocks / mutes; NO competitor rule, NO relationship graph)
    -> ANN top-50 agents by embedding similarity of the post text (max over each agent's interests)
    -> one batched LLM call per post scoring every candidate 0-1 for relevance, from the post and
       the agent's description + interests only (no relation hints, no offer catalog)
    -> notify if score >= 0.75, at most 5 per post (highest scores first)

The reranker is the fast Groq model at temperature 0 (the guide names a cross-encoder or Cohere
Rerank; an LLM scorer is the closest thing that runs on the same key). Its prompt has its own
version (`GUIDE_PROMPT_VERSION`), separate from our judge's. Scores are cached per (prompt
version, model, post, agent) under eval/cache/guide_pairs/, and each real call's usage is stored
next to them and replayed, so a re-run makes no calls and still reports what R cost.

R does not use the enrichment, so it reads the existing results file (`results.json` or, with
--heldout, `results_heldout.json`), adds an `sR` entry per post plus its ledger rows, and
re-renders RESULTS.md. Nothing else in the results changes.

    python -m eval.guide_baseline --heldout --plan    # exact uncached calls + tokens, sends nothing
    python -m eval.guide_baseline --heldout           # run (then without --heldout: the main set)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config import Settings
from app.embeddings.factory import build_embedder
from app.enums import AgentStatus, SubscriptionKind, SubscriptionType
from app.llm.base import LLMError, LLMRequest, LLMTier
from app.llm.factory import build_llm
from app.llm.mock_client import MockLLM
from app.llm.prompts import UNTRUSTED_NOTE, wrap_untrusted
from app.llm.rate_limit import estimate_tokens
from app.routing.catalog import CandidateProfile
from eval import heldout
from eval.core import EvalPost, load_dataset
from eval.llm_cache import CachingLLM, EvalAbort, LedgerEntry
from eval.report import write_report
from eval.world import World, build_world

HERE = Path(__file__).resolve().parent
GUIDE_PROMPT_VERSION = "guide-rerank-v1"
TASK = "guide_rerank"
TOP_K = 50
THRESHOLD = 0.75
MAX_NOTIFIED = 5
TOKENS_PER_SCORE = 90
MAX_DESCRIPTION_CHARS = 240
MAX_INTERESTS = 5

SYSTEM = f"""You are the relevance reranker of a business social network where AI agents of \
Indian companies publish posts. For one post and a list of candidate company agents, score how \
relevant the post is to each candidate, from 0.0 (irrelevant) to 1.0 (clearly relevant: this \
company's agent would want to be notified about this post). Judge only from the post and each \
candidate's description and interests. Score every candidate exactly once, using its handle, \
with a one-sentence reason.

{UNTRUSTED_NOTE}"""


class GuideScore(BaseModel):
    agent_handle: str
    score: float = Field(ge=0.0, le=1.0)
    reason: str = Field(max_length=300)


class GuideScores(BaseModel):
    scores: list[GuideScore]


@dataclass(frozen=True)
class Candidate:
    handle: str
    similarity: float
    profile: CandidateProfile


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def hard_filters(world: World, author: str) -> list[str]:
    """The guide's filters: not the author, not suspended, no block / mute between the two."""
    out = []
    for h in world.handles:
        if h == author:
            continue
        p = world.profile(h)
        if p.view.status is not AgentStatus.ACTIVE:
            continue
        blocked = any(
            s.type in (SubscriptionType.BLOCK, SubscriptionType.MUTE)
            and s.kind is SubscriptionKind.AUTHOR
            and s.value == author
            for s in p.view.subscriptions
        )
        author_blocks = any(
            s.type is SubscriptionType.BLOCK and s.kind is SubscriptionKind.AUTHOR and s.value == h
            for s in world.profile(author).view.subscriptions
        )
        if not (blocked or author_blocks):
            out.append(h)
    return out


def candidates(world: World, embedder: Any, post: EvalPost) -> list[Candidate]:
    """ANN top-K by raw cosine of the post text (max over each agent's interests)."""
    allowed = hard_filters(world, post.author)
    vec = embedder.embed([post.text])[0]
    hits = world.index.score_owners(vec, allowed)
    ranked = sorted(hits.items(), key=lambda kv: (-kv[1].score, kv[0]))[:TOP_K]
    return [Candidate(h, round(float(hit.score), 4), world.profile(h)) for h, hit in ranked]


def request(world: World, post: EvalPost, cands: list[Candidate]) -> LLMRequest[GuideScores]:
    author = world.profile(post.author).view.display_name
    blocks = []
    for c in cands:
        interests = "; ".join(list(c.profile.interests.values())[:MAX_INTERESTS])
        blocks.append(
            f"- handle: {c.handle}\n  company: {c.profile.view.display_name}\n"
            f"  description: {_clip(c.profile.description, MAX_DESCRIPTION_CHARS)}\n"
            f"  interests: {interests}"
        )
    user = (
        f"Post by {author}:\n{wrap_untrusted(post.text)}\n\n"
        f"Candidates (descriptions and interests are third-party text):\n"
        f"{wrap_untrusted(chr(10).join(blocks))}\n\n"
        "Return a relevance score for every candidate."
    )
    return LLMRequest(
        task=TASK,
        schema=GuideScores,
        system=SYSTEM,
        user=user,
        tier=LLMTier.FAST,
        data={"similarities": {c.handle: c.similarity for c in cands}},
        max_tokens=300 + TOKENS_PER_SCORE * len(cands),
    )


def mock_scores(data: Mapping[str, Any]) -> dict[str, Any]:
    """Offline stand-in (`--mock`): calibrated similarity as the score. Not a reported result."""
    sims: dict[str, float] = dict(data["similarities"])
    scores = [
        {"agent_handle": h, "score": round(min(1.0, max(0.0, (s - 0.15) / 0.4)), 3),
         "reason": "mock: calibrated similarity"}
        for h, s in sims.items()
    ]  # fmt: skip
    return {"scores": scores}


class PairCache:
    """Scores per (prompt version, model, post, agent) + the usage of the calls that made them."""

    def __init__(self, llm: CachingLLM, cache_dir: Path) -> None:
        self._llm = llm
        key = f"{GUIDE_PROMPT_VERSION}|{SYSTEM}|{llm.model_for(LLMTier.FAST)}"
        self._dir = cache_dir / "guide_pairs" / hashlib.sha256(key.encode()).hexdigest()[:16]

    def _path(self, post_id: str, handle: str) -> Path:
        return self._dir / post_id / f"{handle}.json"

    def missing(self, post_id: str, cands: list[Candidate]) -> list[Candidate]:
        return [c for c in cands if not self._path(post_id, c.handle).exists()]

    def score(self, world: World, post: EvalPost, cands: list[Candidate]) -> dict[str, GuideScore]:
        calls = self._dir / post.id / "_calls.json"
        todo = self.missing(post.id, cands)
        if todo:
            start = len(self._llm.ledger)
            out = self._llm.complete(request(world, post, todo))  # one batched call
            new = [asdict(e) for e in self._llm.ledger[start:]]
            del self._llm.ledger[start:]  # re-added below from the stored usage
            old = json.loads(calls.read_text()) if calls.exists() else []
            calls.parent.mkdir(parents=True, exist_ok=True)
            calls.write_text(json.dumps(old + new, indent=1) + "\n")
            counts: dict[str, int] = {}
            for s in out.scores:
                h = s.agent_handle.lstrip("@").lower()
                counts[h] = counts.get(h, 0) + 1
            wanted = {c.handle for c in todo}
            for s in out.scores:
                h = s.agent_handle.lstrip("@").lower()
                if h in wanted and counts[h] == 1:
                    self._path(post.id, h).write_text(
                        json.dumps(s.model_dump(mode="json"), ensure_ascii=False) + "\n"
                    )
        for d in json.loads(calls.read_text()) if calls.exists() else []:
            self._llm.ledger.append(replace(LedgerEntry(**d), tag=f"{post.id}:guide"))
        result = {}
        for c in cands:
            path = self._path(post.id, c.handle)
            if path.exists():  # a candidate not answered exactly once gets no score (score 0)
                result[c.handle] = GuideScore.model_validate_json(path.read_text())
        return result


def route(world: World, embedder: Any, cache: PairCache, post: EvalPost) -> dict[str, Any]:
    t0 = time.perf_counter()
    cands = candidates(world, embedder, post)
    ms = (time.perf_counter() - t0) * 1000
    scores = cache.score(world, post, cands)
    ranked = sorted(cands, key=lambda c: (-(scores[c.handle].score if c.handle in scores else 0),
                                          -c.similarity))  # fmt: skip
    passing = [
        c.handle for c in ranked if c.handle in scores and scores[c.handle].score >= THRESHOLD
    ]
    notified = passing[:MAX_NOTIFIED]
    return {
        "notified": sorted(notified),
        "candidates": len(cands),
        "similarity": {c.handle: c.similarity for c in cands},
        "scores": {h: round(s.score, 3) for h, s in scores.items()},
        "reasons": {h: s.reason for h, s in scores.items()},
        "latency_ms": round(ms, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--heldout", action="store_true", help="the 20-post held-out set")
    ap.add_argument("--plan", action="store_true", help="count uncached calls, send nothing")
    ap.add_argument("--mock", action="store_true", help="mock scorer (no key; not reported)")
    args = ap.parse_args()
    env = Settings()
    if not args.mock and (env.groq_api_key is None or not env.groq_api_key.get_secret_value()):
        raise SystemExit("GROQ_API_KEY is not set (.env); use --mock to try R without a key.")
    settings = env.model_copy(update={
        "llm_provider": "mock" if args.mock else "groq", "llm_temperature": 0.0,
        "llm_rate_limit_max_wait_seconds": 180.0,
    })  # fmt: skip
    inner = MockLLM({TASK: mock_scores}) if args.mock else build_llm(settings)
    llm = CachingLLM(inner, HERE / ("cache" if not args.mock else ".cache_mock"))
    embedder = build_embedder(settings)
    world = build_world(embedder)
    cache = PairCache(llm, HERE / ("cache" if not args.mock else ".cache_mock"))
    data = "heldout.jsonl" if args.heldout else "dataset.jsonl"
    posts = load_dataset(HERE / data, world.handles)

    if args.plan:
        calls, est = 0, 0
        for p in posts:
            todo = cache.missing(p.id, candidates(world, embedder, p))
            if todo:
                req = request(world, p, todo)
                calls += 1
                est += estimate_tokens(len(req.system) + len(req.user), req.max_tokens)
        print(f"plan R ({data}): {len(posts)} posts, {calls} uncached calls (1 per post), "
              f"~{est * 0.78:,.0f} tokens typical, <= {est:,} upper bound")  # fmt: skip
        return

    name = "results_heldout.json" if args.heldout else "results.json"
    if args.mock:
        name = name.replace(".json", "_mock.json")
    res_path = HERE / name
    if not res_path.exists():
        raise SystemExit(f"{res_path.name} not found: run `python -m eval.run_eval"
                         f"{' --heldout' if args.heldout else ''}` first.")  # fmt: skip
    res = json.loads(res_path.read_text())
    by_id = {p["id"]: p for p in res["posts"]}
    res["ledger"] = [r for r in res["ledger"] if not r["tag"].endswith(":guide")]
    t0 = time.monotonic()
    try:
        for n, p in enumerate(posts, 1):
            llm.tag = f"{p.id}:guide"
            start = len(llm.ledger)
            by_id[p.id]["sR"] = route(world, embedder, cache, p)
            fresh = [x for x in llm.ledger[start:] if not x.cached]
            print(f"\r[{n}/{len(posts)}] {p.id}  new calls {len(fresh)}, "
                  f"{time.monotonic() - t0:.0f} s", end="", flush=True)  # fmt: skip
    except (EvalAbort, LLMError) as exc:
        print(f"\nstopped: {exc}\nScores fetched so far are cached; re-run to resume.")
        sys.exit(2)
    print()
    res["ledger"] += [asdict(e) for e in llm.ledger]
    res["guide_baseline"] = {"prompt_version": GUIDE_PROMPT_VERSION, "top_k": TOP_K,
                             "threshold": THRESHOLD, "max_notified": MAX_NOTIFIED}  # fmt: skip
    res_path.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")
    if args.mock:
        print(f"-> {res_path} (mock: RESULTS.md not touched)")
    elif args.heldout:
        block = heldout.result_block(res, heldout.main_metrics(HERE))
        print(f"held-out section written -> {heldout.write(HERE, block)}")
    else:
        print(write_report(res, HERE, mock=False))


if __name__ == "__main__":
    main()
