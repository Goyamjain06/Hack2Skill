"""Compliance guardrails applied to every piece of user-facing text.

Education, not advice: no promised returns, no "buy now", no certainty
language, and a risk disclosure on everything the desk says.
"""

from __future__ import annotations

import re

from research_desk.config import DISCLAIMER_EN, DISCLAIMER_HI

_RULES: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\bguarantee(d|s)?\b", re.I), "not guaranteed", "promised outcome"),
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
    (re.compile(r"\b(double|triple)\s+your\s+money\b", re.I), "change in value", "promised returns"),
    (re.compile(r"\b\d+\s*%\s+(guaranteed\s+)?returns?\b", re.I), "uncertain returns", "promised returns"),
]


def enforce(text: str, lang: str = "en", add_disclaimer: bool = True) -> tuple[str, list[str]]:
    """Rewrite non-compliant phrases and append the disclosure."""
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
