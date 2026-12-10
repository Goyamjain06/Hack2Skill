"""Walk-forward replay of the desk's plan over recent history (no look-ahead).

At each rebalance date the replay sees only prices up to that day. It forms the
quant base-rate forecast for every stock, sizes the paper portfolio with the
same ``RiskManager`` rules as the live desk, then holds for one forecast
horizon while applying the paper stop-loss at daily closes.

What it leaves out, on purpose and stated in the app: past news and debates are
not stored, so only the quant part of the forecast is replayed; trading costs
and slippage are ignored. Three holding periods are a tiny sample, so this shows
how the risk rules behave, not that the desk can beat the market.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from research_desk.agents.risk import RiskManager
from research_desk.config import BENCHMARK, MIN_PRICE_HISTORY_DAYS, PLAN_REPLAY_DAYS, ForecastConfig, RiskLimits, sector_of
from research_desk.data.market import compute_features
from research_desk.forecasting import W_DMA, probability, raw_score

#: History needed before the first rebalance so the trend and momentum features exist.
MIN_HISTORY_BEFORE_REPLAY = W_DMA + 10


@dataclass(frozen=True)
class StopEvent:
    """A paper position closed by the stop-loss during the replay."""

    date: str
    ticker: str
    loss_pct: float


@dataclass(frozen=True)
class PlanReplay:
    """Daily value of the paper plan and of the index (both start at 100), plus what happened along the way."""

    dates: list[str]
    plan: list[float]
    benchmark: list[float]
    rebalance_dates: list[str]
    stops: list[StopEvent] = field(default_factory=list)
    n_calls: int = 0
    n_right: int = 0
    brier: float = 0.25

    @property
    def plan_return(self) -> float:
        """Return of the paper plan over the replay, as a fraction."""
        return self.plan[-1] / 100 - 1

    @property
    def benchmark_return(self) -> float:
        """Return of the index over the replay, as a fraction."""
        return self.benchmark[-1] / 100 - 1

    @property
    def max_drawdown(self) -> float:
        """Worst peak-to-trough fall of the paper plan, as a positive fraction."""
        values = np.asarray(self.plan, dtype=float)
        return float(np.max(1 - values / np.maximum.accumulate(values)))

    @property
    def hit_rate(self) -> float:
        """Share of directional calls that were right (0.0 when no call was made)."""
        return self.n_right / self.n_calls if self.n_calls else 0.0


def quant_forecasts(history: pd.DataFrame, k: float, cfg: ForecastConfig) -> tuple[dict[str, float], dict[str, dict]]:
    """Quant-only P(beat the index) for every stock with enough history, as of the last row of ``history``."""
    probabilities: dict[str, float] = {}
    features: dict[str, dict] = {}
    for ticker in history.columns:
        if ticker == BENCHMARK or history[ticker].notna().sum() < MIN_PRICE_HISTORY_DAYS or pd.isna(history[ticker].iloc[-1]):
            continue
        f = compute_features(history, ticker)
        score = raw_score(f.get("rel_6m"), f.get("rel_1m"), f.get("rel_dist_200dma", f.get("dist_200dma")), f.get("vol_1y"))
        probabilities[ticker] = float(np.clip(probability(score, k), cfg.prob_floor, cfg.prob_ceiling))
        features[ticker] = f
    return probabilities, features


def _hold_period(
    px: pd.DataFrame, start: int, end: int, weights: dict[str, float], stop_loss: float
) -> tuple[list[float], list[StopEvent]]:
    """Value of 1 unit of capital on each day after ``start`` up to ``end``, with stopped positions moved to cash."""
    cash = 1.0 - sum(weights.values())
    entry = {t: float(px[t].iloc[start]) for t in weights}
    realised: dict[str, float] = {}
    stops: list[StopEvent] = []
    values: list[float] = []
    for day in range(start + 1, end + 1):
        total = cash
        for ticker, weight in weights.items():
            if ticker in realised:
                total += weight * (1 + realised[ticker])
                continue
            change = float(px[ticker].iloc[day]) / entry[ticker] - 1
            if change <= -stop_loss:
                realised[ticker] = change
                stops.append(StopEvent(pd.Timestamp(px.index[day]).strftime("%Y-%m-%d"), ticker, change))
            total += weight * (1 + change)
        values.append(total)
    return values, stops


def replay_plan(
    prices: pd.DataFrame,
    k: float,
    limits: RiskLimits | None = None,
    cfg: ForecastConfig | None = None,
    days: int = PLAN_REPLAY_DAYS,
) -> PlanReplay | None:
    """Replay the plan over the last ``days`` trading days; ``None`` when there is too little history."""
    cfg = cfg or ForecastConfig()
    limits = limits or RiskLimits()
    if BENCHMARK not in prices.columns:
        return None
    px = prices.astype(float).ffill()
    px = px[px[BENCHMARK].notna()]
    periods = days // cfg.horizon_days
    first = len(px) - 1 - periods * cfg.horizon_days
    if periods < 1 or first < MIN_HISTORY_BEFORE_REPLAY:
        return None

    manager = RiskManager(limits)
    index = px[BENCHMARK]
    plan = [100.0]
    stops: list[StopEvent] = []
    rebalances: list[str] = []
    squared_errors: list[float] = []
    n_calls = n_right = 0
    for period in range(periods):
        start = first + period * cfg.horizon_days
        end = start + cfg.horizon_days
        history = px.iloc[: start + 1]
        probabilities, features = quant_forecasts(history, k, cfg)
        sectors = {t: sector_of(t) for t in probabilities}
        vols = {t: max(float(features[t].get("vol_1y") or 0.25), 0.10) for t in probabilities}
        betas = {t: float(features[t].get("beta_1y") or 1.0) for t in probabilities}
        weights, _, _ = manager.target_weights(probabilities, sectors, vols, betas, history)
        values, period_stops = _hold_period(px, start, end, weights, limits.stop_loss)
        base = plan[-1]
        plan.extend(base * v for v in values)
        stops.extend(period_stops)
        rebalances.append(pd.Timestamp(px.index[start]).strftime("%Y-%m-%d"))

        index_return = float(index.iloc[end] / index.iloc[start] - 1)
        for ticker, p in probabilities.items():
            beat = float(px[ticker].iloc[end] / px[ticker].iloc[start] - 1) > index_return
            squared_errors.append((p - float(beat)) ** 2)
            if p != 0.5:
                n_calls += 1
                n_right += int((p > 0.5) == beat)

    window = px.index[first:]
    return PlanReplay(
        dates=[pd.Timestamp(d).strftime("%Y-%m-%d") for d in window],
        plan=[round(v, 4) for v in plan],
        benchmark=[round(float(v), 4) for v in index.iloc[first:] / index.iloc[first] * 100],
        rebalance_dates=rebalances,
        stops=stops,
        n_calls=n_calls,
        n_right=n_right,
        brier=float(np.mean(squared_errors)) if squared_errors else 0.25,
    )
