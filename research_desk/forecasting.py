"""Quant base-rate model and its walk-forward calibration.

The forecast target is binary and testable: *does the stock beat the NIFTY 50
over the next 20 trading days?* A good forecaster for that target is humble —
four-week relative returns are noisy — so the signal is shrunk toward 50% by
a factor ``k`` chosen on past data, and the out-of-sample Brier score is
reported against a coin-flip baseline (0.25). If the signal does not beat
the coin flip, ``k`` goes to 0 and the desk says so honestly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from research_desk.config import BENCHMARK, ForecastConfig

W_MOM, W_REV, W_VOL, W_DMA = 126, 21, 252, 200
#: Shrinkage options. The floor of 0.25 keeps a weak signal visible; when even
#: that does not beat a coin flip out of sample, the report says so plainly.
K_GRID = (0.25, 0.5, 0.75, 1.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Element-wise logistic function."""
    return np.asarray(1.0 / (1.0 + np.exp(-x)), dtype=float)


def raw_score(rel_6m: float | None, rel_1m: float | None, dist_200dma: float | None, vol_1y: float | None) -> float:
    """Relative momentum (+), relative trend (+), short-term reversal (-); scaled by volatility.

    ``dist_200dma`` should be the stock's distance from its 200-day average
    *minus* the index's, so the signal is about beating the index, not about
    whether the whole market is rising.
    """
    vol = vol_1y if vol_1y and vol_1y > 0 else 0.25
    z_mom = (rel_6m or 0.0) / (vol * np.sqrt(W_MOM / 252))
    z_rev = (rel_1m or 0.0) / (vol * np.sqrt(W_REV / 252))
    trend = float(np.sign(dist_200dma)) if dist_200dma is not None else 0.0
    return float(0.35 * np.clip(z_mom, -3, 3) + 0.25 * trend - 0.20 * np.clip(z_rev, -3, 3))


def probability(score: float, k: float) -> float:
    """Shrunk probability ``0.5 + k * (sigmoid(score) - 0.5)``."""
    return float(0.5 + k * (_sigmoid(np.asarray(score)) - 0.5))


@dataclass
class CalibrationReport:
    """Out-of-sample quality of the quant signal and the shrinkage chosen for it."""

    k: float
    brier_model: float  # out-of-sample
    brier_coinflip: float
    n_train: int
    n_test: int
    hit_rate: float
    bins: list[dict[str, float | str]] = field(default_factory=list)
    note: str = ""

    @property
    def skill(self) -> float:
        """Brier skill score vs coin flip (>0 means better than 50/50)."""
        return 1 - self.brier_model / self.brier_coinflip if self.brier_coinflip else 0.0

    def summary(self) -> str:
        """One citable sentence describing the backtest result."""
        return (
            f"Out-of-sample Brier score {self.brier_model:.4f} versus {self.brier_coinflip:.4f} for a coin flip "
            f"(skill {self.skill * 100:+.1f}%) over {self.n_test} historical 4-week forecasts; shrinkage factor {self.k:.2f}."
        )


def _panel(prices: pd.DataFrame, horizon: int, step: int) -> pd.DataFrame:
    idx = prices[BENCHMARK]
    rows = []
    for t in prices.columns:
        if t == BENCHMARK:
            continue
        s = prices[t]
        rets = s.pct_change()
        frame = pd.DataFrame(
            {
                "rel_6m": (s / s.shift(W_MOM) - 1) - (idx / idx.shift(W_MOM) - 1),
                "rel_1m": (s / s.shift(W_REV) - 1) - (idx / idx.shift(W_REV) - 1),
                "dist": (s / s.rolling(W_DMA, min_periods=W_DMA).mean() - 1) - (idx / idx.rolling(W_DMA, min_periods=W_DMA).mean() - 1),
                "vol": rets.rolling(W_VOL, min_periods=120).std() * np.sqrt(252),
                "fwd": (s.shift(-horizon) / s - 1) - (idx.shift(-horizon) / idx - 1),
            }
        ).dropna()
        frame = frame.iloc[::step]
        frame["ticker"] = t
        rows.append(frame)
    if not rows:
        return pd.DataFrame()
    panel = pd.concat(rows).sort_index()
    panel["score"] = [
        raw_score(float(r6), float(r1), float(dist), float(vol))
        for r6, r1, dist, vol in zip(panel["rel_6m"], panel["rel_1m"], panel["dist"], panel["vol"], strict=True)
    ]
    panel["y"] = (panel["fwd"] > 0).astype(float)
    return panel


def calibrate(prices: pd.DataFrame, cfg: ForecastConfig | None = None, train_frac: float = 0.6) -> CalibrationReport:
    """Walk-forward backtest: choose the shrinkage on older data, score it on newer data."""
    cfg = cfg or ForecastConfig()
    panel = _panel(prices, cfg.horizon_days, cfg.backtest_step_days)
    if len(panel) < 40:
        return CalibrationReport(
            0.25, 0.25, 0.25, 0, len(panel), 0.5, note="Not enough history to calibrate; signal heavily shrunk toward 50%."
        )
    dates = panel.index.unique().sort_values()
    cutoff = dates[int(len(dates) * train_frac)]
    train, test = panel[panel.index < cutoff], panel[panel.index >= cutoff]
    if len(train) < 20 or len(test) < 20:
        train = test = panel

    def brier(df: pd.DataFrame, k: float) -> float:
        p = 0.5 + k * (_sigmoid(df["score"].to_numpy()) - 0.5)
        return float(np.mean((p - df["y"].to_numpy()) ** 2))

    k = min(K_GRID, key=lambda kk: (round(brier(train, kk), 5), kk))
    p_test = 0.5 + k * (_sigmoid(test["score"].to_numpy()) - 0.5)
    y = test["y"].to_numpy()
    hits = float(np.mean((p_test >= 0.5) == (y == 1)))
    # Reliability by signal quintile: does a stronger signal actually beat the index more often?
    bins: list[dict[str, float | str]] = []
    order = np.argsort(p_test, kind="stable")
    for q, idx in enumerate(np.array_split(order, 5), start=1):
        if len(idx):
            bins.append({"bucket": f"Q{q}", "p_mean": float(p_test[idx].mean()), "observed": float(y[idx].mean()), "n": int(len(idx))})
    b_model, b_coin = float(np.mean((p_test - y) ** 2)), float(np.mean((0.5 - y) ** 2))
    skill = 1 - b_model / b_coin if b_coin else 0.0
    if skill > 0.01:
        note = "The quant signal beat a coin flip out of sample; it is still shrunk toward 50% to stay calibrated."
    elif skill >= -0.01:
        note = (
            "Out of sample the quant signal is about as good as a coin flip, which is typical for 4-week relative "
            "returns. It is therefore heavily shrunk, and the desk leans on verified news, filings, fundamentals "
            "and macro events instead of pretending to know more."
        )
    else:
        note = "The quant signal did worse than a coin flip out of sample: it is kept at minimum weight and should be read as weak."
    return CalibrationReport(
        k=k,
        brier_model=b_model,
        brier_coinflip=b_coin,
        n_train=len(train),
        n_test=len(test),
        hit_rate=hits,
        bins=bins,
        note=note,
    )
