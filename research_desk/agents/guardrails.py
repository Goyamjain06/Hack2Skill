"""Compliance guardrails applied to every piece of user-facing text.

Education, not advice: no promised returns, no "buy now", no certainty
language, and a risk disclosure on everything the desk says.

The rules must rewrite *promises*, never *facts*: "it returned +13.41% over
3 months" is a historical number and has to survive untouched, while
"guaranteed 20% returns" is a promise and is rewritten. Rules are applied in
order, most specific first, so one rewrite cannot feed another.
"""

from __future__ import annotations

import re

from research_desk.config import DISCLAIMER_EN, DISCLAIMER_HI

#: A percentage that is a whole token, not the tail of a larger number
#: (so "41%" inside "+13.41%" never matches on its own).
_PCT = r"(?<![\d.])[-+]?\d+(?:\.\d+)?\s*%"
_PROMISE = r"(?:guaranteed|assured|fixed|sure|promised|risk[- ]free)"
_GAINS = r"(?:returns?|profits?|gains?)"
#: "not guaranteed", "no guarantee", "isn't guaranteed", "without guarantee": already compliant.
_NEGATED = r"(?<!\bnot )(?<!\bno )(?<!\bnever )(?<!n't )(?<!\bwithout )"

_RULES: list[tuple[re.Pattern[str], str, str]] = [
    # Promised returns first, so the generic "guaranteed" rule cannot leave "not uncertain returns" behind.
    (re.compile(rf"\b{_PROMISE}\s+{_PCT}\s*{_GAINS}\b", re.I), "uncertain returns", "promised returns"),
    (re.compile(rf"{_PCT}\s+{_PROMISE}\s+{_GAINS}\b", re.I), "uncertain returns", "promised returns"),
    (
        re.compile(rf"\b(?:will|shall)\s+(?:give|deliver|return|earn|make|generate|fetch)\b[^.%]{{0,30}}?{_PCT}", re.I),
        "may or may not deliver a return",
        "promised returns",
    ),
    (re.compile(r"\b(double|triple)\s+your\s+money\b", re.I), "change in value", "promised returns"),
    (re.compile(rf"{_NEGATED}\bguarantee(d|s)?\b", re.I), "not guaranteed", "promised outcome"),
    (re.compile(r"\b(sure[- ]?shot|risk[- ]?free|can'?t lose|cannot lose|no[- ]risk)\b", re.I), "risky", "certainty / no-risk language"),
    (re.compile(r"\b(will|would)\s+(definitely|surely|certainly)\b", re.I), "may", "certainty language"),
    (re.compile(r"\b(definitely|certainly|surely)\b", re.I), "possibly", "certainty language"),
    (
        re.compile(r"\b(you\s+)?(should|must)\s+(buy|sell|invest|exit)\b", re.I),
        "one could research whether to \\3",
        "personal recommendation",
    ),
    (re.compile(r"\b(buy|sell)\s+now\b", re.I), "research further", "call to action"),
    (re.compile(r"\b(strong\s+buy|strong\s+sell)\b", re.I), "higher-conviction view", "rating language"),
    (re.compile(r"\btarget\s+price\b", re.I), "scenario level", "price target"),
]


def enforce(text: str, lang: str = "en", add_disclaimer: bool = True) -> tuple[str, list[str]]:
    """Rewrite non-compliant phrases and append the disclosure.

    Returns the cleaned text and the sorted list of rule labels that fired.
    """
    violations: list[str] = []
    for pattern, replacement, label in _RULES:
        if pattern.search(text):
            violations.append(label)
            text = pattern.sub(replacement, text)
    if add_disclaimer:
        disclaimer = DISCLAIMER_HI if lang == "hi" else DISCLAIMER_EN
        if disclaimer not in text:
            text = f"{text.rstrip()}\n\n⚠️ {disclaimer}"
    return text, sorted(set(violations))
