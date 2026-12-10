"""Pure UI helpers: text summaries under charts, labels that do not rely on colour, and the read-aloud widget."""

import json
import re
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from research_desk.models import Status
from research_desk.ui.charts import calibration_chart, forecast_chart, price_chart, rebased_prices, sector_chart
from research_desk.ui.speech import js_string, speakable, speech_widget_html
from research_desk.ui.summaries import (
    calibration_summary,
    change_rows,
    forecast_rows,
    forecast_summary,
    guard_counts,
    judge_steps,
    pct,
    performance_summary,
    sector_summary,
)
from research_desk.ui.theme import CSS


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


# --- price chart ---------------------------------------------------------------
def test_price_chart_rebases_stock_and_index_to_100():
    days = pd.date_range("2026-06-01", periods=4, freq="B")
    prices = pd.DataFrame({"TCS.NS": [200.0, 210.0, None, 220.0], "^NSEI": [1000.0, 1010.0, 1020.0, 1050.0]}, index=days)
    rebased = rebased_prices(prices, "TCS.NS")
    assert list(rebased.columns) == ["TCS", "NIFTY 50"]
    assert rebased.iloc[0].tolist() == [100.0, 100.0]
    assert rebased.iloc[-1].round(1).tolist() == [110.0, 105.0]
    assert performance_summary(rebased) == (
        "Over the last 3 trading days: TCS +10.0% versus NIFTY 50 +5.0%. TCS is ahead of the index by 5.0 points."
    )
    spec = price_chart(rebased).to_dict()
    assert spec["encoding"]["strokeDash"]["field"] == "Series"  # the index line is dashed, not only a different colour


def test_price_chart_handles_missing_history():
    empty = rebased_prices(pd.DataFrame({"^NSEI": [1.0, 2.0]}), "TCS.NS")
    assert empty.empty
    assert performance_summary(empty) == "Not enough price history to draw this chart."
    one_day = rebased_prices(pd.DataFrame({"TCS.NS": [5.0], "^NSEI": [1.0]}), "TCS.NS")
    assert one_day.empty


# --- light and dark mode -----------------------------------------------------------
def test_config_defines_a_dark_palette():
    theme = tomllib.loads((Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml").read_text())["theme"]
    assert theme["backgroundColor"] == "#ffffff"  # light is the base palette
    assert set(theme["dark"]) >= {"primaryColor", "backgroundColor", "secondaryBackgroundColor", "textColor"}


def test_charts_have_no_ink_colour_that_disappears_on_a_dark_page(baseline):
    """Labels are coloured like their bars (or left to the theme), never near-black."""
    days = pd.date_range("2026-06-01", periods=3, freq="B")
    specs = [
        forecast_chart(forecast_rows(baseline.forecasts)),
        sector_chart({"IT": 20.0, "Financials": 30.0}),
        calibration_chart([{"bucket": "Q1", "p_mean": 0.46, "observed": 0.40, "n": 10}]),
        price_chart(pd.DataFrame({"TCS": [100.0, 101.0, 102.0], "NIFTY 50": [100.0, 100.5, 101.0]}, index=days)),
    ]
    for spec in specs:
        text = json.dumps(spec.to_dict()).lower()
        assert "#111827" not in text and '"black"' not in text and "#000" not in text


def test_stylesheet_uses_no_fixed_light_surface_outside_the_hero():
    outside_hero = "\n".join(line for line in CSS.splitlines() if ".sd-hero" not in line and "linear-gradient" not in line)
    assert "#fff" not in outside_hero.lower() and "#f4f6fb" not in outside_hero.lower() and "#eef2fb" not in outside_hero.lower()
