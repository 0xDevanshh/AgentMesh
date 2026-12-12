"""Server-side entity resolution: map company mentions in post text to registered agents.

An agent is known by its display name, handle and aliases. Matching is whole-word and
case-insensitive (the same matcher as the taxonomy). One extra guard handles brand families
that share a first word: a match that is immediately followed by a capitalized
organization word ("Bajaj" + "Finance") is a *different* company unless that longer phrase
is itself one of the agent's names. So "Bajaj Finance EMI offer" never resolves to Bajaj Auto,
even if Bajaj Auto lists the bare alias "Bajaj".

LLM output is never trusted for resolution: `resolved_agent_id` values the model returns are
discarded and recomputed here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from app.routing.taxonomy import whole_word_pattern

# Words that, after a brand word, name a separate legal entity of the same family.
ORG_SUFFIXES = frozenset(
    {
        "finance", "finserv", "bank", "auto", "motors", "motor", "insurance", "allianz",
        "capital", "securities", "housing", "electric", "electricals", "steel", "pay",
        "money", "cards", "ltd", "limited", "group", "airlines", "airways", "retail",
        "foods", "pharma", "healthcare", "telecom", "energy", "power", "life", "general",
    }
)  # fmt: skip

_NEXT_WORD = re.compile(r"\s+([A-Z][A-Za-z]*)")
MIN_PHRASE_LEN = 3


def normalize_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


@dataclass(frozen=True)
class AgentNames:
    agent_id: str
    handle: str
    display_name: str
    aliases: tuple[str, ...] = ()

    def phrases(self) -> list[str]:
        out = [self.display_name, self.handle, *self.aliases]
        seen: set[str] = set()
        result = []
        for p in out:
            key = normalize_name(p)
            if len(key) >= MIN_PHRASE_LEN and key not in seen:
                seen.add(key)
                result.append(p.strip())
        return result


@dataclass(frozen=True)
class EntityMatch:
    agent_id: str
    phrase: str  # the agent name that matched
    surface: str  # text as it appears in the post
    start: int
    end: int


class AgentDirectory:
    """Names of all registered agents, compiled for whole-word matching."""

    def __init__(self, agents: Iterable[AgentNames]) -> None:
        self._agents = list(agents)
        self._by_norm: dict[str, set[str]] = {}
        self._patterns: list[tuple[str, str, re.Pattern[str]]] = []
        for a in self._agents:
            for phrase in a.phrases():
                self._by_norm.setdefault(normalize_name(phrase), set()).add(a.agent_id)
                self._patterns.append(
                    (a.agent_id, phrase, whole_word_pattern(phrase, plural=False))
                )
        # Longest phrases first so "Swiggy Instamart" wins over "Swiggy".
        self._patterns.sort(key=lambda t: -len(t[1]))

    def __len__(self) -> int:
        return len(self._agents)

    def all_phrases(self) -> list[str]:
        return [p for _, p, _ in self._patterns]

    def _is_known_phrase(self, phrase: str, agent_id: str) -> bool:
        return agent_id in self._by_norm.get(normalize_name(phrase), set())

    def _extends_to_other_org(self, text: str, end: int, agent_id: str, phrase: str) -> bool:
        m = _NEXT_WORD.match(text, end)
        if not m or m.group(1).lower() not in ORG_SUFFIXES:
            return False
        # "Bajaj Auto" is fine for Bajaj Auto; "Bajaj Finance" is someone else.
        return not self._is_known_phrase(f"{phrase} {m.group(1)}", agent_id)

    def find_in_text(self, text: str) -> list[EntityMatch]:
        """Non-overlapping agent mentions in `text`, in order of appearance."""
        taken: list[tuple[int, int]] = []
        matches: list[EntityMatch] = []
        for agent_id, phrase, pattern in self._patterns:
            for m in pattern.finditer(text):
                start, end = m.span()
                if any(start < e and end > s for s, e in taken):
                    continue
                if self._extends_to_other_org(text, end, agent_id, phrase):
                    taken.append((start, end))  # block shorter phrases inside it too
                    continue
                taken.append((start, end))
                matches.append(EntityMatch(agent_id, phrase, m.group(0), start, end))
        return sorted(matches, key=lambda x: x.start)

    def resolve(self, name: str, text: str) -> str | None:
        """Agent id for an entity `name` the model extracted, verified against the text.

        The name must equal one of an agent's names (normalized), and that agent must be
        matched in the text at a position that isn't part of a longer org name. An exact name
        that is ambiguous (two agents) resolves to nothing.
        """
        ids = self._by_norm.get(normalize_name(name), set())
        if len(ids) != 1:
            return None
        (agent_id,) = ids
        if any(m.agent_id == agent_id for m in self.find_in_text(text)):
            return agent_id
        return None
