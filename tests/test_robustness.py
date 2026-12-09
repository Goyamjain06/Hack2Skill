"""P0 robustness: partial provider data must degrade gracefully, never crash.

Both scenarios were seen or found during the live runs on 9 Dec:
1. one stock's prices have gaps that do not line up with another's
   (used to empty the returns table and crash ``RiskManager._metrics``);
2. the index loads but no stock does (used to crash the app on ``available[0]``).
"""

import numpy as np
import pandas as pd
import pytest

from research_desk.agents.debate import DebateStats
from research_desk.agents.risk import MIN_METRIC_DAYS, RiskManager, aligned_returns
from research_desk.config import BENCHMARK, UNIVERSE, RiskLimits
from research_desk.data import loader, market, news, nse_mcp
from research_desk.pipeline import ResearchDesk


def _gappy(prices: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Stock ``a`` is missing the first half of history, stock ``b`` the second half."""
    out = prices.copy()
    half = len(out) // 2
    out.iloc[:half, out.columns.get_loc(a)] = np.nan
    out.iloc[half:, out.columns.get_loc(b)] = np.nan
    return out


def test_non_overlapping_gaps_do_not_crash_portfolio(snapshot, baseline):
    held = ["TCS.NS", "INFY.NS"]
    prices = _gappy(snapshot.prices, *held)
    # The old code used .dropna() across all columns: with these gaps no row survives.
    assert prices[[*held, BENCHMARK]].pct_change(fill_method=None).dropna().empty
    pf = RiskManager(RiskLimits(min_edge=-1.0)).build(baseline.forecasts, prices, snapshot.features)
    assert pf.metrics["metric_days"] >= MIN_METRIC_DAYS
    assert all(np.isfinite(v) for v in pf.metrics.values())
    assert any(s.name.startswith("Worst 20-day") for s in pf.stress_tests)


def test_aligned_returns_keep_moves_across_gaps():
    prices = pd.DataFrame({"A": [100.0, 101.0, np.nan, 103.0], "B": [50.0, 51.0, 52.0, np.nan]})
    rets = aligned_returns(prices, ["A", "B"], lookback=10)
    assert not rets.isna().any().any()
    assert rets.loc[3, "A"] == pytest.approx(103 / 101 - 1)  # the move across A's gap is kept
    assert rets.loc[2, "A"] == 0.0 and rets.loc[3, "B"] == 0.0  # a missing day counts as no move


def test_too_little_history_gives_zero_metrics_and_a_note(snapshot, baseline):
    short = snapshot.prices.tail(10)
    pf = RiskManager(RiskLimits(min_edge=-1.0)).build(baseline.forecasts, short, snapshot.features)
    assert pf.metrics["metric_days"] < MIN_METRIC_DAYS
    assert any("Not enough clean price history" in n for n in pf.notes)


@pytest.fixture
def offline_providers(monkeypatch, tmp_path):
    monkeypatch.setattr(loader, "CACHE_PATH", tmp_path / "snap.pkl")
    monkeypatch.setitem(news._NSE_STATE, "blocked", True)
    monkeypatch.setitem(nse_mcp._STATE, "blocked", True)


def test_index_but_no_stock_falls_back_instead_of_empty(monkeypatch, snapshot, offline_providers):
    only_index = snapshot.prices[[BENCHMARK]]
    monkeypatch.setattr(market, "fetch_prices", lambda tickers, period="5y": only_index)
    tickers = list(UNIVERSE)
    with pytest.raises(market.MarketDataError):
        loader.load_live_snapshot(tickers)
    snap = loader.load_snapshot(tickers)
    assert snap.mode == "offline-fixture" and snap.tickers  # never an empty stock list
    assert "no stock" in snap.errors[0]


def test_short_history_stock_is_left_out_not_fatal(monkeypatch, snapshot, offline_providers):
    prices = snapshot.prices.copy()
    prices.iloc[:-10, prices.columns.get_loc("ITC.NS")] = np.nan  # only 10 days of ITC
    monkeypatch.setattr(market, "fetch_prices", lambda tickers, period="5y": prices)
    snap = loader.load_live_snapshot(list(UNIVERSE), with_text_sources=False)
    assert "ITC.NS" not in snap.tickers and len(snap.tickers) == len(UNIVERSE) - 1
    assert any("ITC.NS" in e for e in snap.errors)


def test_unexpected_provider_exception_never_escapes(monkeypatch, offline_providers):
    def boom(tickers, period="5y"):
        raise KeyError("Close")

    monkeypatch.setattr(market, "fetch_prices", boom)
    snap = loader.load_snapshot(["TCS.NS", "INFY.NS"])
    assert snap.mode == "offline-fixture" and "KeyError" in snap.errors[0]


# --- truthful engine labels ------------------------------------------------------------


def test_engine_label_counts_tasks():
    stats = DebateStats()
    assert stats.engine_label() == "rule-based"
    stats.record("Bull", [])
    stats.record("Bear", None)
    stats.record("Skeptic", [])
    assert stats.engine_label() == "gemini 2/3, rules 1/3"
    assert stats.failed_roles == ["Bear"]


class FlakyLLM:
    """Answers every task except the skeptic, which 'times out'."""

    enabled = True
    model = "flaky"
    engine_name = "gemini:flaky"

    def __init__(self):
        self.usage = {"calls": 0}

    def generate_json(self, system, prompt):
        self.usage["calls"] += 1
        if "SKEPTIC" in system:
            return None
        return {"claims": []}


def test_partial_gemini_failure_is_reported_honestly(snapshot, baseline):
    result = ResearchDesk(llm=FlakyLLM()).run(snapshot, deep_dive={"TCS.NS"}, calibration=baseline.calibration)
    stats = result.analyses["TCS.NS"].debate_stats
    # Bull and bear answer (with no claims, so no rebuttals are needed); the skeptic fails.
    assert stats.failed_roles == ["Skeptic"]
    assert result.analyses["TCS.NS"].forecast.engine == "gemini 2/3, rules 1/3"
    assert result.engine == "gemini:flaky (2/3 debate tasks)"
    assert result.analyses["INFY.NS"].forecast.engine == "rule-based"


class DeadLLM(FlakyLLM):
    def generate_json(self, system, prompt):
        return None


def test_all_gemini_failures_show_rule_based(snapshot, baseline):
    result = ResearchDesk(llm=DeadLLM()).run(snapshot, deep_dive={"TCS.NS"}, calibration=baseline.calibration)
    assert result.engine == "rule-based (Gemini unavailable)"
    assert result.analyses["TCS.NS"].forecast.engine == "gemini 0/3, rules 3/3"
