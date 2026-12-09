"""Live NSE market data via yfinance, turned into citable documents.

Numbers the agents use are computed here, deterministically, and written into
``PRICE``/``FUNDAMENTAL`` documents. Agents may only quote numbers that exist
in those passages, which is what makes hallucinated figures detectable.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from research_desk.config import BENCHMARK, BENCHMARK_NAME, company_name, symbol
from research_desk.data.store import make_doc_id
from research_desk.models import DocKind, Document, utcnow

log = logging.getLogger(__name__)

PROVIDER = "Yahoo Finance (via yfinance)"

# Trading-day windows
W_1M, W_3M, W_6M, W_12M = 21, 63, 126, 252


class MarketDataError(RuntimeError):
    """Raised when live market data cannot be fetched."""


def fetch_prices(tickers: list[str], period: str = "5y") -> pd.DataFrame:
    """Daily adjusted close prices, one column per ticker (benchmark included)."""
    import yfinance as yf  # imported lazily so tests run without network

    symbols = list(dict.fromkeys([*tickers, BENCHMARK]))
    try:
        raw = yf.download(
            symbols,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
            group_by="column",
        )
    except Exception as exc:  # network / provider errors
        raise MarketDataError(f"yfinance download failed: {exc}") from exc
    if raw is None or raw.empty:
        raise MarketDataError("yfinance returned no data")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(close, pd.DataFrame):
        close = close.to_frame(symbols[0])
    if close.shape[1] == 1 and len(symbols) == 1:
        close.columns = symbols
    close = close.dropna(how="all").ffill()
    missing = [s for s in symbols if s not in close.columns or close[s].dropna().empty]
    if BENCHMARK in missing:
        raise MarketDataError("benchmark data missing")
    if missing:
        log.warning("No price data for %s", missing)
        close = close.drop(columns=[m for m in missing if m in close.columns])
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close


def fetch_fundamentals(ticker: str) -> dict[str, Any]:
    """Selected company metrics. Returns {} if the provider fails."""
    import yfinance as yf

    keys = {
        "trailingPE": "Trailing P/E",
        "forwardPE": "Forward P/E",
        "priceToBook": "Price/Book",
        "returnOnEquity": "Return on equity",
        "debtToEquity": "Debt/Equity",
        "revenueGrowth": "Revenue growth (YoY)",
        "earningsGrowth": "Earnings growth (YoY)",
        "profitMargins": "Profit margin",
        "dividendYield": "Dividend yield",
        "marketCap": "Market cap",
    }
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception as exc:
        log.warning("fundamentals failed for %s: %s", ticker, exc)
        return {}
    return {label: info[k] for k, label in keys.items() if info.get(k) is not None}


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def _ret(series: pd.Series, window: int) -> float | None:
    s = series.dropna()
    if len(s) <= window:
        return None
    return float(s.iloc[-1] / s.iloc[-1 - window] - 1)


def _rsi(series: pd.Series, window: int = 14) -> float | None:
    s = series.dropna()
    if len(s) <= window + 1:
        return None
    delta = s.diff().dropna()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain.iloc[-1] / loss.iloc[-1] if loss.iloc[-1] > 0 else np.inf
    return float(100 - 100 / (1 + rs))


def compute_features(prices: pd.DataFrame, ticker: str) -> dict[str, Any]:
    """Momentum, trend, volatility and risk features as of the last close.

    Values are floats (or ``None`` when there is not enough history), except
    ``last_date``, the ISO date of the last close.
    """
    s = prices[ticker].dropna()
    idx = prices[BENCHMARK].dropna()
    rets = s.pct_change().dropna()
    idx_rets = idx.pct_change().dropna()
    feats: dict[str, Any] = {
        "last_price": float(s.iloc[-1]),
        "last_date": pd.Timestamp(s.index[-1]).strftime("%Y-%m-%d"),
        "ret_1m": _ret(s, W_1M),
        "ret_3m": _ret(s, W_3M),
        "ret_6m": _ret(s, W_6M),
        "ret_12m": _ret(s, W_12M),
        "idx_ret_1m": _ret(idx, W_1M),
        "idx_ret_3m": _ret(idx, W_3M),
        "idx_ret_6m": _ret(idx, W_6M),
        "vol_1m": float(rets.tail(W_1M).std() * np.sqrt(252)) if len(rets) > W_1M else None,
        "vol_1y": float(rets.tail(W_12M).std() * np.sqrt(252)) if len(rets) > 60 else None,
        "rsi_14": _rsi(s),
    }
    for w, key in ((W_1M, "rel_1m"), (W_3M, "rel_3m"), (W_6M, "rel_6m")):
        a, b = _ret(s, w), _ret(idx, w)
        feats[key] = None if a is None or b is None else a - b
    if len(s) >= 200 and len(idx) >= 200:
        dma200 = float(s.tail(200).mean())
        feats["dma_200"] = dma200
        dist = float(s.iloc[-1] / dma200 - 1)
        feats["dist_200dma"] = dist
        feats["rel_dist_200dma"] = dist - float(idx.iloc[-1] / idx.tail(200).mean() - 1)
    else:
        feats["dma_200"] = feats["dist_200dma"] = feats["rel_dist_200dma"] = None
    joined = pd.concat([rets, idx_rets], axis=1, join="inner").tail(W_12M)
    if len(joined) > 60:
        cov = np.cov(joined.iloc[:, 0], joined.iloc[:, 1])
        feats["beta_1y"] = float(cov[0, 1] / cov[1, 1]) if cov[1, 1] > 0 else None
    else:
        feats["beta_1y"] = None
    window = s.tail(W_12M)
    feats["max_drawdown_1y"] = float((window / window.cummax() - 1).min())
    feats["ret_1d"] = float(rets.iloc[-1]) if len(rets) else None
    feats["vol_daily"] = float(rets.tail(W_12M).std()) if len(rets) > 20 else None
    return feats


def pct(x: float | None, signed: bool = True) -> str:
    """Format a fraction as a percentage (``0.0123`` -> ``"+1.23%"``); ``"n/a"`` when missing."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x * 100:+.2f}%" if signed else f"{x * 100:.2f}%"


def price_document(ticker: str, feats: dict[str, Any], fetched_at: datetime | None = None) -> Document:
    """One sentence per statistic so each can be cited on its own."""
    sym = symbol(ticker)
    lines = [
        f"{sym} last close was INR {feats['last_price']:.2f} on {feats['last_date']}.",
        f"{sym} 1-month return was {pct(feats['ret_1m'])} versus {pct(feats['idx_ret_1m'])} for the {BENCHMARK_NAME}.",
        f"{sym} 3-month return was {pct(feats['ret_3m'])} versus {pct(feats['idx_ret_3m'])} for the {BENCHMARK_NAME}.",
        f"{sym} 6-month return was {pct(feats['ret_6m'])} versus {pct(feats['idx_ret_6m'])} for the {BENCHMARK_NAME}.",
    ]
    if feats.get("dma_200") is not None:
        lines.append(f"{sym} trades {pct(feats['dist_200dma'])} from its 200-day average price of INR {feats['dma_200']:.2f}.")
    if feats.get("vol_1y") is not None:
        lines.append(f"{sym} annualised volatility over 1 year is {pct(feats['vol_1y'], signed=False)}.")
    if feats.get("beta_1y") is not None:
        lines.append(f"{sym} beta to the {BENCHMARK_NAME} over 1 year is {feats['beta_1y']:.2f}.")
    if feats.get("rsi_14") is not None:
        lines.append(f"{sym} 14-day RSI is {feats['rsi_14']:.1f}.")
    lines.append(f"{sym} maximum drawdown over 1 year is {pct(feats['max_drawdown_1y'])}.")
    return Document(
        doc_id=make_doc_id(DocKind.PRICE, ticker, f"{ticker}:{feats['last_date']}"),
        kind=DocKind.PRICE,
        source_name=PROVIDER,
        title=f"{company_name(ticker)} price statistics",
        text="\n".join(lines),
        ticker=ticker,
        url=f"https://finance.yahoo.com/quote/{ticker}",
        fetched_at=fetched_at or utcnow(),
    )


def _fmt_fundamental(label: str, value: Any) -> str:
    if label in {"Return on equity", "Revenue growth (YoY)", "Earnings growth (YoY)", "Profit margin"}:
        return pct(float(value))
    if label == "Dividend yield":
        v = float(value)
        return f"{v:.2f}%" if v > 1 else pct(v, signed=False)  # provider changed units over time
    if label == "Market cap":
        return f"INR {float(value) / 1e7:,.0f} crore"
    if label == "Debt/Equity":
        return f"{float(value):.1f}"
    return f"{float(value):.2f}"


def fundamentals_document(ticker: str, fundamentals: dict[str, Any]) -> Document | None:
    """One citable sentence per available fundamental; ``None`` if there are none."""
    if not fundamentals:
        return None
    sym = symbol(ticker)
    lines = [f"{sym} {label} is {_fmt_fundamental(label, v)}." for label, v in fundamentals.items()]
    return Document(
        doc_id=make_doc_id(DocKind.FUNDAMENTAL, ticker, f"{ticker}:{sorted(fundamentals.items())}"),
        kind=DocKind.FUNDAMENTAL,
        source_name=PROVIDER,
        title=f"{company_name(ticker)} key fundamentals",
        text="\n".join(lines),
        ticker=ticker,
        url=f"https://finance.yahoo.com/quote/{ticker}/key-statistics",
    )
