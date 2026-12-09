"""Builds a market snapshot (prices + documents) from live sources, with a
labelled fallback chain so the app never crashes during judging:

    live data  ->  last successful live fetch (cached)  ->  synthetic fixtures

A live fetch only counts as successful if at least one stock (not just the
index) has enough price history to analyse.
"""

from __future__ import annotations

import logging
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from research_desk.config import MIN_PRICE_HISTORY_DAYS, UNIVERSE, symbol
from research_desk.data import fixtures, market, news, nse_mcp
from research_desk.models import Document, utcnow

log = logging.getLogger(__name__)

#: Last successful live snapshot, reused (and labelled as such) if a provider
#: rate-limits us mid-demo. Better stale-but-real than synthetic.
CACHE_PATH = Path(os.getenv("SIGNAL_DESK_CACHE", Path(__file__).resolve().parents[2] / ".cache" / "last_live_snapshot.pkl"))

LIVE_SOURCES = [
    "Yahoo Finance via yfinance — NSE daily prices, NIFTY 50 index, company fundamentals, ticker news",
    "Google News RSS (India edition) — company headlines",
    "NSE corporate announcements API — exchange filings (best effort)",
    "Reserve Bank of India press-release RSS — policy/macro events",
    "NSE official MCP servers (mcp.nseindia.in) — official price cross-check and recent corporate actions",
]


@dataclass
class MarketSnapshot:
    """Prices, fundamentals and documents from one fetch, with how they were obtained."""

    prices: pd.DataFrame
    features: dict[str, dict]
    documents: list[Document]
    mode: str  # "live" | "live-cached" | "offline-fixture"
    sources: list[str]
    errors: list[str] = field(default_factory=list)
    fetched_at: datetime = field(default_factory=utcnow)

    @property
    def tickers(self) -> list[str]:
        """Stocks that have usable prices (the benchmark excluded)."""
        return list(self.features)


def usable_tickers(prices: pd.DataFrame, tickers: list[str], min_days: int = MIN_PRICE_HISTORY_DAYS) -> list[str]:
    """Tickers with at least ``min_days`` non-missing closes, in the order requested."""
    return [t for t in tickers if t in prices.columns and int(prices[t].notna().sum()) >= min_days]


def _company_docs(ticker: str) -> tuple[list[Document], list[str]]:
    docs: list[Document] = []
    errors: list[str] = []
    query = UNIVERSE.get(ticker, {}).get("query", symbol(ticker))
    fundamentals = market.fetch_fundamentals(ticker)
    fdoc = market.fundamentals_document(ticker, fundamentals)
    if fdoc:
        docs.append(fdoc)
    else:
        errors.append(f"No fundamentals for {ticker}")
    headlines = news.dedupe(news.fetch_google_news(f"{query} share", ticker) + news.fetch_yfinance_news(ticker))
    if not headlines:
        errors.append(f"No news for {ticker}")
    docs.extend(headlines[:10])
    docs.extend(news.fetch_nse_announcements(ticker))
    return docs, errors


def load_live_snapshot(tickers: list[str], with_text_sources: bool = True) -> MarketSnapshot:
    """Fetch everything live. Raises ``MarketDataError`` if no stock can be analysed."""
    prices = market.fetch_prices(tickers)
    available = usable_tickers(prices, tickers)
    if not available:
        raise market.MarketDataError(
            f"the index loaded but no stock had {MIN_PRICE_HISTORY_DAYS}+ days of prices (provider outage or partial data)"
        )
    features = {t: market.compute_features(prices, t) for t in available}
    docs: list[Document] = [market.price_document(t, features[t]) for t in available]
    errors: list[str] = [f"Not enough price data for {t}; left out of this run" for t in tickers if t not in available]
    if with_text_sources:
        with ThreadPoolExecutor(max_workers=7) as pool:
            official = pool.submit(nse_mcp.fetch_official_documents, features)
            for company_docs, errs in pool.map(_company_docs, available):
                docs.extend(company_docs)
                errors.extend(errs)
            official_docs, official_errors = official.result()
        docs.extend(official_docs)
        errors.extend(official_errors)
        docs.extend(news.fetch_rbi_press_releases())
    return MarketSnapshot(prices, features, docs, "live", LIVE_SOURCES, errors)


def load_offline_snapshot(tickers: list[str], reason: str = "") -> MarketSnapshot:
    """Synthetic, clearly labelled data for tests and as the last fallback."""
    prices = fixtures.synthetic_prices(tickers)
    features = {t: market.compute_features(prices, t) for t in tickers}
    docs: list[Document] = [market.price_document(t, features[t]) for t in tickers]
    for t in tickers:
        fdoc = market.fundamentals_document(t, fixtures.synthetic_fundamentals(t))
        if fdoc:
            fdoc.source_name = fixtures.FIXTURE_SOURCE
            docs.append(fdoc)
    for d in docs:
        d.source_name = fixtures.FIXTURE_SOURCE
    docs.extend(fixtures.synthetic_news(tickers))
    errors = [reason] if reason else []
    return MarketSnapshot(prices, features, docs, "offline-fixture", ["Synthetic offline fixtures (NOT real market data)"], errors)


def _save_cache(snapshot: MarketSnapshot) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_PATH.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(snapshot, fh)
        tmp.replace(CACHE_PATH)
    except OSError as exc:
        log.info("Could not cache snapshot: %s", exc)


def _load_cache(tickers: list[str]) -> MarketSnapshot | None:
    # Only ever reads a file this app wrote itself (never user-supplied).
    try:
        with CACHE_PATH.open("rb") as fh:
            snap = pickle.load(fh)  # noqa: S301 - trusted, app-written cache
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError):
        return None
    if not isinstance(snap, MarketSnapshot) or not set(tickers) <= set(snap.features):
        return None
    keep = set(tickers)
    snap.features = {t: f for t, f in snap.features.items() if t in keep}
    snap.documents = [d for d in snap.documents if d.ticker is None or d.ticker in keep]
    return snap


def load_snapshot(tickers: list[str], prefer_live: bool = True) -> MarketSnapshot:
    """Live data if possible, else the last live fetch, else synthetic fixtures. Never raises."""
    if not prefer_live:
        return load_offline_snapshot(tickers)
    try:
        snapshot = load_live_snapshot(tickers)
    except Exception as exc:  # any provider failure must degrade, not crash the app
        reason = str(exc) if isinstance(exc, market.MarketDataError) else f"{type(exc).__name__}: {exc}"
        cached = _load_cache(tickers)
        if cached is not None:
            log.warning("Live fetch failed, reusing last live snapshot: %s", reason)
            cached.mode = "live-cached"
            cached.errors = [f"Live refresh failed ({reason}); showing the last successful live fetch."]
            return cached
        log.warning("Live data unavailable, using offline fixtures: %s", reason)
        return load_offline_snapshot(tickers, reason=f"Live data unavailable: {reason}")
    _save_cache(snapshot)
    return snapshot
