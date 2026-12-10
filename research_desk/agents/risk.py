"""Risk Manager: turns forecasts into a long-only PAPER portfolio.

Sizing: weight ∝ edge / volatility, where edge = P(beat) - 50%. Then hard
limits are enforced (per-stock, per-sector, gross exposure), the book is
stress-tested, and exposure is scaled down until every stress loss fits the
drawdown budget. No real money, orders or broker connections exist here.

Robustness: providers sometimes return gaps, or a stock with a shorter history
than the others. Returns are therefore aligned so one stock's missing days can
never wipe out the whole sample (which used to crash the metrics step).
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from research_desk.config import (
    BENCHMARK,
    METRICS_LOOKBACK_DAYS,
    MIN_METRIC_DAYS,
    RATE_SHOCK_50BPS,
    REPLAY_LOOKBACK_DAYS,
    REPLAY_WINDOW_DAYS,
    RiskLimits,
    symbol,
)
from research_desk.models import Forecast, Portfolio, Position, StressResult

log = logging.getLogger(__name__)

EMPTY_METRICS = {
    "expected_volatility": 0.0,
    "hist_sharpe_1y": 0.0,
    "hist_max_drawdown_1y": 0.0,
    "benchmark_sharpe_1y": 0.0,
    "metric_days": 0,
}


def aligned_returns(prices: pd.DataFrame, cols: list[str], lookback: int) -> pd.DataFrame:
    """Daily returns for ``cols`` over the last ``lookback`` usable days.

    Each stock's return is measured from its own previous available close, so
    a gap does not lose the move across it. Days where no stock traded are
    dropped; a day one stock is missing counts as "no move" (0%) for that stock
    instead of deleting the day for every stock. Partial provider data then
    degrades the numbers slightly rather than emptying them.
    """
    present = [c for c in cols if c in prices.columns]
    if not present:
        return pd.DataFrame()
    frame = prices[present].astype(float)
    rets = pd.concat({c: frame[c].dropna().pct_change() for c in present}, axis=1)
    return rets.dropna(how="all").fillna(0.0).tail(lookback)


def cap_weights(raw: dict[str, float], sectors: dict[str, str], limits: RiskLimits) -> dict[str, float]:
    """Scale to gross target, then iteratively enforce stock and sector caps."""
    total = sum(raw.values())
    if total <= 0:
        return {}
    w = {t: limits.max_gross * v / total for t, v in raw.items()}
    for _ in range(50):
        changed = False
        for t in w:
            if w[t] > limits.max_position + 1e-12:
                w[t] = limits.max_position
                changed = True
        by_sector: dict[str, float] = {}
        for t, v in w.items():
            by_sector[sectors[t]] = by_sector.get(sectors[t], 0.0) + v
        for sec, sw in by_sector.items():
            if sw > limits.max_sector + 1e-12:
                scale = limits.max_sector / sw
                for t in w:
                    if sectors[t] == sec:
                        w[t] *= scale
                changed = True
        if not changed:
            break
    if sum(w.values()) > limits.max_gross:
        scale = limits.max_gross / sum(w.values())
        w = {t: v * scale for t, v in w.items()}
    return w


class RiskManager:
    """Sizes the paper portfolio within hard limits and stress-tests it."""

    name = "Risk Manager"

    def __init__(self, limits: RiskLimits | None = None) -> None:
        """Use the default limits unless others are given."""
        self.limits = limits or RiskLimits()

    def stress_tests(
        self, weights: dict[str, float], sectors: dict[str, str], betas: dict[str, float], prices: pd.DataFrame
    ) -> list[StressResult]:
        """Four stress scenarios; each loss is compared with the drawdown budget."""
        lim = self.limits.max_drawdown
        results: list[StressResult] = []
        crash = sum(w * betas.get(t, 1.0) * -0.10 for t, w in weights.items())
        results.append(StressResult("Market crash: NIFTY 50 falls 10%", crash, -crash <= lim, "Loss = sum(weight x beta x -10%)."))
        hike = sum(w * RATE_SHOCK_50BPS.get(sectors[t], RATE_SHOCK_50BPS["Other"]) for t, w in weights.items())
        results.append(
            StressResult("Surprise RBI hike of +50 bps", hike, -hike <= lim, "Documented per-sector shock table (config.RATE_SHOCK_50BPS).")
        )
        if weights:
            top = max(weights, key=lambda t: weights[t])
            blow = weights[top] * -0.30
            results.append(
                StressResult(
                    f"Single-stock blow-up: {symbol(top)} falls 30%",
                    blow,
                    -blow <= lim,
                    "Largest position gaps down 30% (e.g. fraud confirmed).",
                )
            )
        rets = aligned_returns(prices, list(weights), REPLAY_LOOKBACK_DAYS)
        if len(rets) >= REPLAY_WINDOW_DAYS:
            port = rets.mul(pd.Series({t: weights[t] for t in rets.columns}), axis=1).sum(axis=1)
            rolling = (1 + port).rolling(REPLAY_WINDOW_DAYS).apply(np.prod, raw=True) - 1
            worst = float(rolling.min()) if rolling.notna().any() else 0.0
            results.append(
                StressResult(
                    "Worst 20-day window in the last 2 years (historical replay)",
                    worst,
                    -worst <= lim,
                    f"Today's weights replayed over {len(rets)} past trading days.",
                )
            )
        elif weights:
            log.info("Historical replay skipped: only %d usable days of returns", len(rets))
        return results

    def target_weights(
        self,
        probabilities: dict[str, float],
        sectors: dict[str, str],
        vols: dict[str, float],
        betas: dict[str, float],
        prices: pd.DataFrame,
    ) -> tuple[dict[str, float], list[StressResult], float]:
        """Weights from edge ÷ volatility within the caps, scaled down until every stress loss fits the budget.

        Returns ``(weights, stress results, scale applied)``. Used for today's
        portfolio and for the historical replay, so both follow the same rules.
        """
        lim = self.limits
        candidates = {t: (p - 0.5) / vols[t] for t, p in probabilities.items() if p - 0.5 >= lim.min_edge}
        weights = cap_weights(candidates, sectors, lim)
        stress = self.stress_tests(weights, sectors, betas, prices)
        total_scale = 1.0
        for _ in range(6):  # historical replay compounds, so iterate to convergence
            worst = min((s.loss_pct for s in stress), default=0.0)
            if worst >= -lim.max_drawdown or not weights:
                break
            scale = 0.995 * lim.max_drawdown / -worst
            total_scale *= scale
            weights = {t: w * scale for t, w in weights.items()}
            stress = self.stress_tests(weights, sectors, betas, prices)
        return weights, stress, total_scale

    def build(self, forecasts: list[Forecast], prices: pd.DataFrame, features: dict[str, dict]) -> Portfolio:
        """Size positions, enforce limits, stress-test and scale down until every stress loss fits."""
        lim = self.limits
        notes: list[str] = []
        sectors = {f.ticker: f.sector for f in forecasts}
        vols = {f.ticker: max(float(features.get(f.ticker, {}).get("vol_1y") or 0.25), 0.10) for f in forecasts}
        betas = {f.ticker: float(features.get(f.ticker, {}).get("beta_1y") or 1.0) for f in forecasts}
        probabilities = {f.ticker: f.p_outperform for f in forecasts}
        weights, stress, total_scale = self.target_weights(probabilities, sectors, vols, betas, prices)
        skipped = [symbol(f.ticker) for f in forecasts if f.p_outperform - 0.5 < lim.min_edge]
        if skipped:
            notes.append(f"Not held (P(beat) below {0.5 + lim.min_edge:.0%}): {', '.join(skipped)}.")
        if total_scale < 1.0:
            notes.append(f"Exposure scaled to {total_scale:.0%} so the worst stress loss fits the {lim.max_drawdown:.0%} drawdown budget.")

        by_ticker = {f.ticker: f for f in forecasts}
        positions: list[Position] = []
        invested = 0.0
        for t, w in sorted(weights.items(), key=lambda kv: kv[1], reverse=True):
            price = float(features[t]["last_price"])
            qty = math.floor(w * lim.capital_inr / price)
            if qty <= 0:
                continue
            value = qty * price
            invested += value
            positions.append(
                Position(
                    t,
                    by_ticker[t].name,
                    sectors[t],
                    value / lim.capital_inr,
                    round(value, 2),
                    round(price, 2),
                    qty,
                    round(price * (1 - lim.stop_loss), 2),
                    by_ticker[t].p_outperform,
                )
            )

        metrics = self._metrics({p.ticker: p.weight for p in positions}, prices)
        if positions and metrics["metric_days"] < MIN_METRIC_DAYS:
            notes.append("Not enough clean price history to compute portfolio metrics; they are shown as 0.")
        if not positions:
            notes.append("No position clears the bar: the desk stays in cash. Holding cash is a valid decision.")
        return Portfolio(positions, round(lim.capital_inr - invested, 2), lim.capital_inr, metrics, stress, notes)

    def _metrics(self, weights: dict[str, float], prices: pd.DataFrame) -> dict[str, float]:
        """Expected volatility, and an in-sample one-year replay of today's weights (Sharpe, max drawdown)."""
        cols = [t for t in weights if t in prices.columns]
        if not cols or BENCHMARK not in prices.columns:
            return dict(EMPTY_METRICS)
        rets = aligned_returns(prices, [*cols, BENCHMARK], METRICS_LOOKBACK_DAYS)
        if len(rets) < MIN_METRIC_DAYS:
            return {**EMPTY_METRICS, "metric_days": len(rets)}
        w = np.array([weights[t] for t in cols])
        port = rets[cols].to_numpy() @ w
        cov = np.cov(rets[cols].to_numpy(), rowvar=False) * 252
        exp_vol = float(np.sqrt(max(float(w @ np.atleast_2d(cov) @ w), 0.0)))
        rf_daily = self.limits.risk_free_rate / 252

        def sharpe(r: np.ndarray) -> float:
            sd = r.std()
            return float((r.mean() - rf_daily) / sd * np.sqrt(252)) if sd > 0 else 0.0

        curve = np.cumprod(1 + port)
        mdd = float((curve / np.maximum.accumulate(curve) - 1).min())
        return {
            "expected_volatility": round(exp_vol, 4),
            "hist_sharpe_1y": round(sharpe(port), 2),
            "hist_max_drawdown_1y": round(mdd, 4),
            "benchmark_sharpe_1y": round(sharpe(rets[BENCHMARK].to_numpy()), 2),
            "metric_days": len(rets),
        }
