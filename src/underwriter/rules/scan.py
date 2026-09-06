"""Scan operations / third-party text against guidebook restriction phrases."""

from __future__ import annotations

import re

_DISCLAIMER_MARKERS = (
    "does not",
    "do not",
    "don't",
    "do no ",
    "not provide",
    "not engage",
    "not involved",
    "refrain",
    "we never",
    "excluding",
    "excluded",
    "excludes",
    "exclude clients",
    "compliance confirmation",
    "without",
    "no history",
    "not have",
    "we avoid",
    "avoid engaging",
)

_STRIP_PREFIXES = re.compile(
    r"^(do not|don't|exclude|avoid|limit|require|prohibit|never|no|provide|"
    r"providing|offer|offering|engage in|engaging in|use of|any)\b[\s:,-]*",
    re.IGNORECASE,
)

_EXCLUSION_START = re.compile(
    r"^(do not|don't|exclude|avoid|prohibit|never|no )\b",
    re.IGNORECASE,
)


def has_compliance_disclaimer(narrative: str) -> bool:
    """Presence-detect the BOP 'Compliance Confirmation' block (not G1–G16)."""
    return "compliance confirmation" in (narrative or "").lower()


def is_exclusion_rule(rule: str) -> bool:
    return bool(_EXCLUSION_START.match((rule or "").strip()))


def restriction_phrases(rule: str) -> list[str]:
    """Turn a guidebook restriction sentence into searchable noun phrases."""
    cleaned = (rule or "").strip()
    for _ in range(4):
        nxt = _STRIP_PREFIXES.sub("", cleaned).strip()
        if nxt == cleaned:
            break
        cleaned = nxt
    cleaned = re.sub(r"\.$", "", cleaned)
    parts = re.split(r",|;| or | and ", cleaned)
    phrases: list[str] = []
    for part in parts:
        token = re.sub(r"\s+", " ", part).strip().lower()
        token = re.sub(r"^(to |from |with |for |any |all |the |of )+", "", token)
        for _ in range(3):
            nxt = _STRIP_PREFIXES.sub("", token).strip()
            if nxt == token:
                break
            token = nxt
        if len(token) >= 16:
            phrases.append(token)
        elif len(token) >= 12 and " " in token:
            phrases.append(token)
    if not phrases and len(cleaned) >= 12:
        phrases.append(cleaned.lower())
    return phrases


def _sentence_containing(text: str, start: int) -> str:
    left_candidates = [text.rfind(sep, 0, start) for sep in (".", "\n", ";", "!")]
    left = max(left_candidates)
    right_positions = [text.find(sep, start) for sep in (".", "\n", ";", "!")]
    right_hits = [pos for pos in right_positions if pos >= 0]
    right = min(right_hits) if right_hits else len(text)
    return text[left + 1 : right + 1]


def find_restriction_hits(text: str, rules: list[str]) -> list[dict[str, str]]:
    """Return exclusion-style rules that appear as positive (non-disclaimed) hits."""
    haystack = (text or "").lower()
    if not haystack:
        return []
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for rule in rules:
        if not is_exclusion_rule(rule):
            continue
        for phrase in restriction_phrases(rule):
            pos = 0
            matched = False
            while True:
                start = haystack.find(phrase, pos)
                if start < 0:
                    break
                sentence = _sentence_containing(haystack, start)
                if not any(marker in sentence for marker in _DISCLAIMER_MARKERS):
                    if rule not in seen:
                        seen.add(rule)
                        hits.append({"rule": rule, "phrase": phrase})
                    matched = True
                    break
                pos = start + max(len(phrase), 1)
            if matched:
                break
    return hits
