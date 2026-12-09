"""Builds a market snapshot (prices + documents) from live sources, with a
labelled synthetic fallback so the app never crashes during judging."""

from __future__ import annotations

import logging
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from research_desk.config import UNIVERSE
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
    "NSE official MCP servers (mcp.nseindia.in) — official price cross-check and corporate actions",
]


@dataclass
class MarketSnapshot:
    prices: pd.DataFrame
    features: dict[str, dict]
    documents: list[Document]
    mode: str  # "live" | "offline-fixture"
    sources: list[str]
    errors: list[str] = field(default_factory=list)
    fetched_at: datetime = field(default_factory=utcnow)

    @property
    def tickers(self) -> list[str]:
        return list(self.features)


def _company_docs(ticker: str) -> tuple[list[Document], list[str]]:
    docs: list[Document] = []
    errors: list[str] = []
    query = UNIVERSE.get(ticker, {}).get("query", ticker.replace(".NS", ""))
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
    prices = market.fetch_prices(tickers)
    available = [t for t in tickers if t in prices.columns]
    features = {t: market.compute_features(prices, t) for t in available}
    docs: list[Document] = [market.price_document(t, features[t]) for t in available]
    errors: list[str] = [f"No price data for {t}" for t in tickers if t not in available]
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
    if not prefer_live:
        return load_offline_snapshot(tickers)
    try:
        snapshot = load_live_snapshot(tickers)
    except market.MarketDataError as exc:
        cached = _load_cache(tickers)
        if cached is not None:
            log.warning("Live fetch failed, reusing last live snapshot: %s", exc)
            cached.mode = "live-cached"
            cached.errors = [f"Live refresh failed ({exc}); showing the last successful live fetch."]
            return cached
        log.warning("Live data unavailable, using offline fixtures: %s", exc)
        return load_offline_snapshot(tickers, reason=f"Live data unavailable: {exc}")
    _save_cache(snapshot)
    return snapshot
