"""Pure UI helpers: text summaries under charts, labels that do not rely on colour, and the read-aloud widget."""

import json
import re

import pytest

from research_desk.models import Status
from research_desk.ui.speech import js_string, speakable, speech_widget_html
from research_desk.ui.summaries import (
    calibration_summary,
    change_rows,
    forecast_rows,
    forecast_summary,
    guard_counts,
    judge_steps,
    pct,
    sector_summary,
)


def test_pct_formats():
    assert pct(0.553) == "55%"
    assert pct(0.053, signed=True) == "+5.3%"


def test_guard_counts_include_every_status():
    counts = guard_counts([Status.ACCEPTED, Status.QUARANTINED, Status.ACCEPTED])
    assert counts == {Status.ACCEPTED: 2, Status.UNVERIFIED: 0, Status.QUARANTINED: 1}


def test_forecast_rows_label_direction_without_colour(baseline):
    rows = forecast_rows(baseline.forecasts)
    for row in rows:
        arrow = "▲" if row["Points vs coin flip"] >= 0 else "▼"
        assert row["Label"].startswith(arrow) and row["Label"].endswith("%")


def test_forecast_summary_names_leaders_and_laggards(baseline):
    text = forecast_summary(baseline.forecasts)
    best = max(baseline.forecasts, key=lambda f: f.p_outperform)
    assert best.ticker.removesuffix(".NS") in text
    assert f"of {len(baseline.forecasts)} stocks are within" in text
    assert forecast_summary([]) == "No forecasts yet."


def test_change_rows_skip_tiny_moves_and_unknown_stocks():
    rows = change_rows({"TCS.NS": 0.55, "INFY.NS": 0.50, "OLD.NS": 0.6}, {"TCS.NS": 0.52, "INFY.NS": 0.5001})
    assert rows == [{"Stock": "TCS", "Before": "55%", "After": "52%", "Change (pts)": -3.0}]


def test_judge_steps_start_at_coin_flip_and_end_at_forecast(baseline):
    fc = baseline.forecasts[0]
    steps = judge_steps(fc)
    assert steps[0] == {"Step": "Start: coin flip", "Points": 50.0}
    assert steps[-1]["Points"] == round(fc.p_outperform * 100, 1)
    assert len(steps) == len(fc.adjustments) + 2


def test_sector_and_calibration_summaries():
    assert sector_summary({"IT": 20.0, "Financials": 30.0}, 0.17) == (
        "Sector weights: Financials 30.0%, IT 20.0%. Cash: 17%. No sector may exceed 35%."
    )
    assert sector_summary({}, 1.0) == "No positions: 100% of capital stays in cash."
    bins = [{"bucket": "Q1", "p_mean": 0.46, "observed": 0.40, "n": 10}, {"bucket": "Q5", "p_mean": 0.54, "observed": 0.6, "n": 10}]
    assert calibration_summary(bins) == (
        "In the weakest signal bucket (Q1) 40% of past calls beat the index (forecast 46%); in the strongest (Q5) 60% did (forecast 54%)."
    )
    assert calibration_summary([]) == "Not enough history to measure calibration."


# --- read-aloud widget -------------------------------------------------------
ATTACK = 'Nice stock </script><img src=x onerror="alert(1)"> & more'


def test_script_breakout_is_impossible():
    page = speech_widget_html(ATTACK, "en")
    assert page.count("</script>") == 1  # only the template's own closing tag
    assert "<img" not in page  # markup only survives as escaped data (\u003cimg) inside a JS string
    literal = re.search(r"const text = (.*);", page).group(1)
    assert json.loads(literal) == speakable(ATTACK)  # the text survives intact as data


def test_js_string_escapes_markup_characters():
    assert js_string("<a>&") == '"\\u003ca\\u003e\\u0026"'


@pytest.mark.parametrize(("lang", "voice", "html_lang"), [("en", "en-IN", 'lang="en"'), ("hi", "hi-IN", 'lang="hi"')])
def test_widget_is_accessible_and_uses_the_right_voice(lang, voice, html_lang):
    page = speech_widget_html("**नमस्ते** test", lang)
    assert f'u.lang = "{voice}"' in page and html_lang in page
    assert page.count('type="button"') == 2  # real, keyboard-operable buttons
    assert 'role="status"' in page and 'aria-live="polite"' in page  # spoken state is announced
    assert "focus-visible" in page  # visible keyboard focus
    assert "aria-label" in page
    assert "play.disabled = true" in page  # browsers without speech get a message, not a dead button


def test_speakable_strips_markdown():
    assert speakable("**Bold** _it_ ⚠️ `code` # h") == "Bold it  code  h"
