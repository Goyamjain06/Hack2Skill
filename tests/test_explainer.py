"""Gemini explanations are fact-checked: a figure that is not in the verified facts sends the desk back to its template."""

import pytest

from research_desk.agents.explainer import explain, template_en, template_hi, unsupported_numbers
from research_desk.agents.guardrails import enforce


class OneAnswer:
    enabled = True

    def __init__(self, text):
        self.text = text

    def generate_json(self, system, prompt):
        return {"explanation": self.text}


def test_invented_figure_falls_back_to_the_template(baseline):
    fc = baseline.forecasts[0]
    text, notes = explain(fc, "en", OneAnswer("Profits jumped 47.3% last quarter, so this looks strong."))
    assert text == enforce(template_en(fc), "en")[0]
    assert notes and "47.3" in notes[0]


def test_faithful_rewrite_is_kept(baseline):
    fc = baseline.forecasts[0]
    p = round(fc.p_outperform * 100)
    answer = f"The desk gives about a {p}% chance that this stock beats the NIFTY 50 over the next 4 weeks."
    text, notes = explain(fc, "en", OneAnswer(answer))
    assert text.startswith(answer)
    assert not any("fact check" in n for n in notes)


def test_hindi_digits_are_checked_too(baseline):
    fc = baseline.forecasts[0]
    text, notes = explain(fc, "hi", OneAnswer("मुनाफ़ा ४७.३% बढ़ा।"))
    assert text == enforce(template_hi(fc), "hi")[0]
    assert notes and "fact check" in notes[0]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("fell about 10.7% while the index fell 16.7%", []),  # rounding of -10.67% / -16.72% is fine
        ("there are 2 reasons", []),  # small plain counts are not figures
        ("Profit rose 15%", ["15"]),
        ("price near INR 358.7", []),
    ],
)
def test_unsupported_numbers(text, expected):
    facts = "RELIANCE outperformed the NIFTY 50 over 6 months (-10.67% vs -16.72%). Average INR 358.68."
    assert unsupported_numbers(text, facts) == expected
