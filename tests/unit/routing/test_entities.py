"""Entity resolution: whole-word, case-insensitive, brand-family disambiguation."""

from __future__ import annotations

import pytest

from app.routing.entities import AgentDirectory, AgentNames

DIRECTORY = AgentDirectory(
    [
        AgentNames("a-bajajauto", "bajajauto", "Bajaj Auto", ("Bajaj",)),
        AgentNames("a-hdfc", "hdfcbank", "HDFC Bank", ("HDFC",)),
        AgentNames("a-swiggy", "swiggy", "Swiggy", ("Swiggy Instamart",)),
        AgentNames("a-phonepe", "phonepe", "PhonePe"),
    ]
)


def ids(text: str) -> list[str]:
    return [m.agent_id for m in DIRECTORY.find_in_text(text)]


# ---------- the Bajaj case ----------


def test_bajaj_finance_does_not_resolve_to_bajaj_auto() -> None:
    text = "Bajaj Finance EMI offer on consumer durables"
    assert ids(text) == []
    assert DIRECTORY.resolve("Bajaj Finance", text) is None
    # Even if the model returns just the shared first word, context says it's not Bajaj Auto.
    assert DIRECTORY.resolve("Bajaj", text) is None


@pytest.mark.parametrize(
    "text",
    [
        "Bajaj Auto launches a new Pulsar",
        "Festive bookings open for Bajaj motorcycles",  # lowercase next word: still the brand
        "bajaj auto Q3 sales up 12%",
    ],
)
def test_bajaj_auto_resolves(text: str) -> None:
    assert ids(text) == ["a-bajajauto"]


@pytest.mark.parametrize(
    "text", ["Bajaj Finserv results", "Bajaj Housing Finance IPO", "Bajaj Allianz cover"]
)
def test_other_bajaj_group_companies_do_not_resolve(text: str) -> None:
    assert ids(text) == []


# ---------- matching rules ----------


def test_whole_word_and_case_insensitive() -> None:
    assert ids("pay with PHONEPE today") == ["a-phonepe"]
    assert ids("phonepeplus is not phonepe-adjacent?") == ["a-phonepe"]  # only the 2nd word
    assert ids("SwiggyOne members") == []


def test_longest_alias_wins_and_no_double_counting() -> None:
    matches = DIRECTORY.find_in_text("Swiggy Instamart now delivers in 10 minutes")
    assert [(m.agent_id, m.phrase) for m in matches] == [("a-swiggy", "Swiggy Instamart")]


def test_brand_followed_by_its_own_suffix_still_resolves() -> None:
    # "HDFC" + "Bank" is HDFC Bank's own display name, not a different org.
    assert ids("Offer on HDFC Bank credit cards") == ["a-hdfc"]


def test_resolve_requires_presence_in_text() -> None:
    assert DIRECTORY.resolve("Swiggy", "Zomato Gold relaunch") is None  # hallucinated entity
    assert DIRECTORY.resolve("swiggy", "Order on Swiggy tonight") == "a-swiggy"


def test_ambiguous_exact_name_resolves_to_nobody() -> None:
    d = AgentDirectory(
        [AgentNames("a1", "tata_motors", "Tata", ()), AgentNames("a2", "tata_steel", "Tata", ())]
    )
    assert d.resolve("Tata", "Tata announces results") is None
