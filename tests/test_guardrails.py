"""Guardrails must rewrite promises but never corrupt historical facts.

Regression: on 9 Dec a live Gemini explanation said "+13.41% returns" and the
old rule rewrote the "41% returns" part, producing "+13.uncertain returns".
"""

import pytest

from research_desk.agents import guardrails


def clean(text: str) -> tuple[str, list[str]]:
    return guardrails.enforce(text, add_disclaimer=False)


@pytest.mark.parametrize(
    "fact",
    [
        "Over 3 months, it posted a +13.41% returns versus +8.64% for the benchmark.",
        "INFY delivered 6.04% returns last month.",
        "Return on equity is +29.95% and the dividend yield is 4.26%.",
        "There is no guarantee that this continues.",
        "Past performance is not guaranteed to repeat.",
        "Partnerships don't guarantee near-term upside.",
    ],
)
def test_historical_numbers_and_negated_guarantees_are_untouched(fact):
    text, violations = clean(fact)
    assert text == fact
    assert violations == []


@pytest.mark.parametrize(
    "promise, must_not_remain",
    [
        ("This stock offers guaranteed 20% returns.", "20%"),
        ("Earn 15% assured profit in a month.", "15%"),
        ("It will give you 30% in four weeks.", "30%"),
        ("Double your money with this pick.", "Double your money"),
    ],
)
def test_promised_returns_are_rewritten(promise, must_not_remain):
    text, violations = clean(promise)
    assert "promised returns" in violations
    assert must_not_remain not in text


def test_no_double_negatives_or_chained_rewrites():
    text, violations = clean("A guaranteed 25% return, guaranteed!")
    assert "not uncertain" not in text and "not not" not in text
    assert "promised returns" in violations and "promised outcome" in violations


def test_disclaimer_is_always_appended_once():
    text, _ = guardrails.enforce("Plain sentence.")
    again, _ = guardrails.enforce(text)
    assert again.count("Educational research only") == 1
