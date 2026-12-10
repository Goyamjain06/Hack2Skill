"""Walk-forward replay of the plan: no look-ahead, stop-losses work, and the edge cases are handled."""

import numpy as np
import pandas as pd
import pytest

from research_desk.backtest import PlanReplay, StopEvent, replay_plan
from research_desk.config import PLAN_REPLAY_DAYS, RiskLimits
from research_desk.ui.summaries import replay_summary

N = 420


def make_prices(crash_at: int | None = None) -> pd.DataFrame:
    """A steady winner, a steady loser and a flat index; optionally the winner crashes ``crash_at`` days before the end."""
    days = pd.bdate_range("2025-01-01", periods=N)
    wiggle = np.sin(np.arange(N) / 3.0) * 0.004
    winner = 100 * np.cumprod(1 + 0.002 + wiggle)
    loser = 100 * np.cumprod(1 - 0.001 + wiggle)
    index = 1000 * np.cumprod(1 + wiggle / 2)
    if crash_at is not None:
        tail = np.arange(crash_at)
        winner[-crash_at:] = winner[-crash_at - 1] * 0.88 * 0.98**tail
    return pd.DataFrame({"TCS.NS": winner, "ITC.NS": loser, "^NSEI": index}, index=days)


def test_replay_shape_and_limits(snapshot):
    replay = replay_plan(snapshot.prices, k=0.5)
    assert replay is not None
    assert len(replay.dates) == len(replay.plan) == len(replay.benchmark) == PLAN_REPLAY_DAYS + 1
    assert replay.plan[0] == replay.benchmark[0] == 100.0
    assert len(replay.rebalance_dates) == 3
    assert 0.0 <= replay.max_drawdown < 1.0
    assert 0 <= replay.n_right <= replay.n_calls
    assert 0.0 <= replay.brier <= 1.0


def test_winner_is_held_within_the_position_cap():
    replay = replay_plan(make_prices(), k=1.0)
    assert replay is not None and replay.stops == []
    # Only the winner clears the bar, and it is capped at 15% of capital: +0.2%/day for 60 days on 15%.
    expected = 0.15 * (1.002**60 - 1)
    assert replay.plan_return == pytest.approx(expected, abs=0.004)
    assert replay.n_right == replay.n_calls == 6  # 2 stocks x 3 dates, all called correctly


def test_stop_loss_closes_the_position_and_caps_the_damage():
    replay = replay_plan(make_prices(crash_at=10), k=1.0)
    assert replay is not None
    assert len(replay.stops) == 1
    stop = replay.stops[0]
    assert stop.ticker == "TCS.NS" and stop.loss_pct <= -RiskLimits().stop_loss
    # After the stop the position is cash: the plan stops moving although the stock keeps falling 2% a day.
    after_stop = replay.plan[-10:]
    assert max(after_stop) - min(after_stop) < 1e-9
    assert replay.max_drawdown < 0.03  # a 15% position that lost ~10%


def test_no_look_ahead():
    """Changing prices in the last holding period must not change anything decided before it."""
    calm, crashed = replay_plan(make_prices(), k=1.0), replay_plan(make_prices(crash_at=10), k=1.0)
    assert calm is not None and crashed is not None
    assert calm.plan[:41] == crashed.plan[:41]
    assert calm.rebalance_dates == crashed.rebalance_dates


def test_no_skill_means_cash():
    replay = replay_plan(make_prices(), k=0.0)
    assert replay is not None
    assert set(replay.plan) == {100.0} and replay.n_calls == 0 and replay.max_drawdown == 0.0
    assert "stayed in cash" in replay_summary(replay, 0.10)


def test_too_little_history_or_no_index():
    assert replay_plan(make_prices().tail(150), k=1.0) is None
    assert replay_plan(make_prices().drop(columns="^NSEI"), k=1.0) is None


def test_summary_sentence():
    replay = PlanReplay(
        dates=["d"] * 61,
        plan=[100.0, 104.0, 98.8] + [103.0] * 58,
        benchmark=[100.0] * 60 + [99.0],
        rebalance_dates=["a", "b", "c"],
        stops=[StopEvent("2026-11-20", "TCS.NS", -0.09)],
        n_calls=36,
        n_right=20,
        brier=0.249,
    )
    assert replay.max_drawdown == pytest.approx(0.05)
    assert replay_summary(replay, 0.10) == (
        "Over the last 60 trading days the paper plan returned +3.0% versus -1.0% for the NIFTY 50. "
        "Its worst peak-to-trough fall was 5.0%, inside the 10% limit. 1 stop-loss was hit. "
        "Of 36 four-week calls in the replay, 20 were right (56%)."
    )
    assert "above the 4% limit" in replay_summary(replay, 0.04)
