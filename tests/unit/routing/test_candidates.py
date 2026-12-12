from __future__ import annotations

import numpy as np

from app.enums import CandidateSource, Relation, SubscriptionKind, SubscriptionType
from app.routing.candidates import CandidateConfig, generate_candidates
from app.routing.catalog import AgentCatalog
from app.routing.filters import SubRule
from app.routing.relations import ExpandedCategory
from tests.unit.routing.fake_index import FakeVectorIndex
from tests.unit.routing.routing_fixtures import post, profile, unit

PAYMENTS = ExpandedCategory(
    "payments", 0.6, derived=True, relation=Relation.PAYMENT_PARTNER, via="food_delivery"
)


def cfg(max_candidates: int) -> CandidateConfig:
    return CandidateConfig(top_k=10, max_candidates=max_candidates, sim_floor=0.15, sim_ceil=0.55)


def setup() -> tuple[AgentCatalog, FakeVectorIndex]:
    upi_follow = SubRule(SubscriptionType.FOLLOW, SubscriptionKind.ENTITY, "upi")
    author_follow = SubRule(SubscriptionType.FOLLOW, SubscriptionKind.AUTHOR, "swiggy")
    catalog = AgentCatalog(
        [
            profile("phonepe", follows=("payments",)),
            profile("bank", follows=("banking",)),
            profile("upifan", subs=(upi_follow,)),
            profile("fan", subs=(author_follow,)),
            profile("semantic"),
            profile("mentioned"),
            profile("named"),
        ]
    )
    index = FakeVectorIndex()
    index.replace_owner("id-semantic", ["i-semantic"], unit(1, 0.1)[None, :])
    index.replace_owner("id-bank", ["i-bank"], unit(0, 1)[None, :])  # orthogonal: below floor
    index.replace_owner("id-ghost", ["g"], unit(1, 0)[None, :])  # not in catalog
    return catalog, index


def run(**kw: object) -> dict[str, set[str]]:
    catalog, index = setup()
    p = post(
        categories=(*post().categories, PAYMENTS),
        entity_names=("upi", "diwali"),
        mentions=("id-mentioned",),
        named_agents={"id-named": "Named"},
        **kw,
    )
    cset = generate_candidates(p, catalog, index, cfg(100))
    return {c.agent_id.removeprefix("id-"): {s.value for s in c.sources} for c in cset.candidates}


def test_union_of_all_sources_with_provenance() -> None:
    got = run()
    assert got["phonepe"] == {"tag"}  # via the DERIVED payments category
    assert got["upifan"] == {"tag"}  # entity follow
    assert got["fan"] == {"tag"}  # author follow
    assert got["semantic"] == {"ann"}
    assert got["mentioned"] == {"mention"}
    assert got["named"] == {"entity"}
    assert "bank" not in got  # below SIM_FLOOR and no tag match
    assert "ghost" not in got  # index entry without a catalog profile


def test_cap_keeps_mentions_and_named_first() -> None:
    catalog, index = setup()
    p = post(
        categories=(*post().categories, PAYMENTS),
        mentions=("id-mentioned",),
        named_agents={"id-named": "Named"},
    )
    cset = generate_candidates(p, catalog, index, cfg(2))
    assert [c.agent_id for c in cset.candidates] == ["id-mentioned", "id-named"]
    assert cset.before_cap > 2
    assert cset.by_source[CandidateSource.TAG.value] >= 1


def test_ann_hit_is_attached() -> None:
    catalog, index = setup()
    cset = generate_candidates(post(), catalog, index, cfg(9))
    sem = next(c for c in cset.candidates if c.agent_id == "id-semantic")
    assert sem.ann_hit is not None and sem.ann_hit.score > 0.9
    assert np.isclose(sem.ann_hit.score, float(unit(1, 0.1) @ unit(1, 0)))


def test_cap_prefers_strong_tag_match_over_weak_ann_hit() -> None:
    catalog = AgentCatalog([profile("partner", follows=("payments",)), profile("weak")])
    index = FakeVectorIndex()
    index.replace_owner("id-weak", ["w"], unit(1, 3)[None, :])  # cos 0.32 -> sem 0.41
    p = post(categories=(*post().categories, PAYMENTS))
    cset = generate_candidates(p, catalog, index, cfg(1))
    assert [c.agent_id for c in cset.candidates] == ["id-partner"]  # 0.35*0.6=0.21 > 0.40*0.41=0.17
