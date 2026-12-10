"""Pure helpers that turn desk results into table rows and one-line text summaries.

Every chart in the app has a text summary under it, so the information never
depends on seeing colours or shapes. Nothing here calls Streamlit.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

from research_desk.backtest import PlanReplay
from research_desk.config import BENCHMARK_NAME, symbol
from research_desk.models import Forecast, Status

#: Forecasts this close to 50% are described as "about a coin flip".
NEAR_COIN_FLIP_POINTS = 2.0
#: Ignore forecast moves smaller than this (probability, not points) in the "What changed" table.
MIN_VISIBLE_CHANGE = 0.0005


def pct(x: float, signed: bool = False) -> str:
    """Whole-percent label (``0.553`` -> ``"55%"``); signed shows one decimal, e.g. ``"+5.3%"``."""
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.0f}%"


def guard_counts(statuses: Iterable[Status]) -> dict[Status, int]:
    """How many documents ended in each guard status (every status present, zero if unused)."""
    counts = dict.fromkeys(Status, 0)
    for status in statuses:
        counts[status] += 1
    return counts


def forecast_rows(forecasts: Iterable[Forecast]) -> list[dict[str, Any]]:
    """Rows for the forecast chart; ``Label`` repeats the direction as an arrow so colour is not needed."""
    rows = []
    for fc in forecasts:
        points = round((fc.p_outperform - 0.5) * 100, 1)
        arrow = "▲" if points >= 0 else "▼"
        rows.append(
            {
                "Stock": symbol(fc.ticker),
                "Company": fc.name,
                "Probability": fc.p_outperform,
                "Points vs coin flip": points,
                "Lean": fc.direction,
                "Label": f"{arrow} {pct(fc.p_outperform)}",
            }
        )
    return rows


def forecast_summary(forecasts: Iterable[Forecast], top: int = 3) -> str:
    """One sentence naming the strongest leans either way and how many are near a coin flip."""
    ranked = sorted(forecasts, key=lambda f: f.p_outperform, reverse=True)
    if not ranked:
        return "No forecasts yet."
    ups = [f for f in ranked if (f.p_outperform - 0.5) * 100 > NEAR_COIN_FLIP_POINTS]
    downs = [f for f in reversed(ranked) if (0.5 - f.p_outperform) * 100 > NEAR_COIN_FLIP_POINTS]
    near = len(ranked) - len(ups) - len(downs)

    def names(items: list[Forecast]) -> str:
        return ", ".join(f"{symbol(f.ticker)} {pct(f.p_outperform)}" for f in items[:top])

    parts = []
    if ups:
        parts.append(f"Most likely to beat the {BENCHMARK_NAME}: {names(ups)}.")
    if downs:
        parts.append(f"Most likely to lag it: {names(downs)}.")
    parts.append(f"{near} of {len(ranked)} stocks are within {NEAR_COIN_FLIP_POINTS:.0f} points of a coin flip.")
    return " ".join(parts)


def change_rows(before: Mapping[str, float], after: Mapping[str, float]) -> list[dict[str, Any]]:
    """Forecasts that moved after a feed item, as table rows."""
    rows = []
    for ticker, old in before.items():
        new = after.get(ticker)
        if new is None or abs(new - old) < MIN_VISIBLE_CHANGE:
            continue
        rows.append({"Stock": symbol(ticker), "Before": pct(old), "After": pct(new), "Change (pts)": round((new - old) * 100, 1)})
    return rows


def judge_steps(fc: Forecast) -> list[dict[str, Any]]:
    """The judge's arithmetic from a coin flip to the final probability, as table rows."""
    steps: list[dict[str, Any]] = [{"Step": "Start: coin flip", "Points": 50.0}]
    steps += [{"Step": label, "Points": round(delta * 100, 1)} for label, delta in fc.adjustments]
    steps.append({"Step": "Final probability (clipped to 30–70%)", "Points": round(fc.p_outperform * 100, 1)})
    return steps


def sector_summary(weights: Mapping[str, float], cash_share: float) -> str:
    """Sentence describing the paper portfolio's sector weights (weights in percent of capital)."""
    if not weights:
        return f"No positions: {pct(cash_share)} of capital stays in cash."
    ordered = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
    listed = ", ".join(f"{sector} {weight:.1f}%" for sector, weight in ordered)
    return f"Sector weights: {listed}. Cash: {pct(cash_share)}. No sector may exceed 35%."


def calibration_summary(bins: Iterable[Mapping[str, Any]]) -> str:
    """Sentence comparing forecast and observed hit rates from the weakest to the strongest signal bucket."""
    rows = list(bins)
    if not rows:
        return "Not enough history to measure calibration."
    first, last = rows[0], rows[-1]
    return (
        f"In the weakest signal bucket ({first['bucket']}) {float(first['observed']) * 100:.0f}% of past calls beat the index "
        f"(forecast {float(first['p_mean']) * 100:.0f}%); in the strongest ({last['bucket']}) "
        f"{float(last['observed']) * 100:.0f}% did (forecast {float(last['p_mean']) * 100:.0f}%)."
    )


def performance_summary(rebased: pd.DataFrame) -> str:
    """Sentence comparing the stock's return with the index over the charted period (both rebased to 100)."""
    if rebased.empty:
        return "Not enough price history to draw this chart."
    returns = [f"{name} {float(rebased[name].iloc[-1]) - 100:+.1f}%" for name in rebased.columns]
    text = f"Over the last {len(rebased)} trading days: " + " versus ".join(returns) + "."
    if len(rebased.columns) > 1:
        first, second = rebased.columns[0], rebased.columns[1]
        gap = float(rebased[first].iloc[-1]) - float(rebased[second].iloc[-1])
        text += f" {first} is {'ahead of' if gap >= 0 else 'behind'} the index by {abs(gap):.1f} points."
    return text


def replay_summary(replay: PlanReplay, drawdown_limit: float) -> str:
    """Sentences describing how the replayed plan did against the index, its worst fall and its stop-losses."""
    days = len(replay.dates) - 1
    side = "inside" if replay.max_drawdown <= drawdown_limit else "above"
    stops = len(replay.stops)
    text = (
        f"Over the last {days} trading days the paper plan returned {pct(replay.plan_return, signed=True)} versus "
        f"{pct(replay.benchmark_return, signed=True)} for the {BENCHMARK_NAME}. Its worst peak-to-trough fall was "
        f"{replay.max_drawdown * 100:.1f}%, {side} the {drawdown_limit:.0%} limit. "
        f"{stops} stop-loss{'' if stops == 1 else 'es'} {'was' if stops == 1 else 'were'} hit."
    )
    if replay.n_calls:
        text += f" Of {replay.n_calls} four-week calls in the replay, {replay.n_right} were right ({replay.hit_rate:.0%})."
    else:
        text += " The desk made no directional call, so the plan stayed in cash."
    return text
