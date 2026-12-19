"""Small rule-based fallback used only when no model bundle is installed."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Entity:
    text: str
    label: str
    start: int
    end: int


_ORG_NAMES = ("Telkom University", "OpenAI", "Google", "Microsoft", "Apple", "Amazon", "United Nations")
_ORG_SUFFIX = re.compile(r"\b(?:[A-Z][\w&.-]*\s+){0,3}(?:University|Institute|Corporation|Corp\.|Inc\.|Ltd\.|Company)\b")
_LOCATIONS = ("New York", "San Francisco", "Jakarta", "Bandung", "Surabaya", "Indonesia", "London", "Paris", "Singapore", "Tokyo", "United States")
_KNOWN_PEOPLE = ("Muhammad Haikal", "Ada Lovelace", "Grace Hopper", "Alan Turing")


def _matches(text: str, phrases: tuple[str, ...], label: str) -> list[Entity]:
    return [
        Entity(match.group(), label, match.start(), match.end())
        for phrase in phrases
        for match in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.IGNORECASE)
    ]


def predict_entities(text: str) -> list[Entity]:
    candidates = _matches(text, _ORG_NAMES, "ORGANIZATION")
    candidates.extend(_matches(text, _LOCATIONS, "LOCATION"))
    candidates.extend(_matches(text, _KNOWN_PEOPLE, "PERSON"))
    candidates.extend(Entity(m.group(), "ORGANIZATION", m.start(), m.end()) for m in _ORG_SUFFIX.finditer(text))

    excluded = set(_ORG_NAMES) | set(_LOCATIONS)
    for match in re.finditer(r"\b[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?(?:\s+[A-Z][a-z]+){1,2}\b", text):
        value = match.group()
        if value in excluded or any(value.startswith(name) for name in excluded):
            continue
        if match.start() == 0 and value.split()[0] in {"The", "A", "An", "Today", "Yesterday"}:
            continue
        candidates.append(Entity(value, "PERSON", match.start(), match.end()))

    candidates.sort(key=lambda item: (item.start, -(item.end - item.start), item.label))
    accepted: list[Entity] = []
    for candidate in candidates:
        overlap = next((item for item in accepted if candidate.start < item.end and item.start < candidate.end), None)
        if overlap:
            if candidate.label == overlap.label:
                continue
            if candidate.text in _ORG_NAMES or candidate.text in _LOCATIONS or candidate.text in _KNOWN_PEOPLE:
                accepted.remove(overlap)
                accepted.append(candidate)
            continue
        accepted.append(candidate)
    return sorted(accepted, key=lambda item: item.start)
