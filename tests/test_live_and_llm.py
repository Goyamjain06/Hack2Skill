"""Live-data code path (with mocked providers) and the Gemini debate path
(with a fake LLM), so both are tested without network access or API keys."""

import re
import sys
import types

import pandas as pd
import pytest

from research_desk.agents.explainer import explain
from research_desk.config import BENCHMARK, DISCLAIMER_EN
from research_desk.data import fixtures, loader, news, nse_mcp
from research_desk.models import DocKind, Status
from research_desk.pipeline import ResearchDesk

TICKERS = ["INFY.NS", "TCS.NS", "MARUTI.NS"]


@pytest.fixture
def fake_providers(monkeypatch, tmp_path):
    prices = fixtures.synthetic_prices(TICKERS)

    def download(symbols, **kwargs):
        cols = [s for s in symbols if s in prices.columns]
        return pd.concat({"Close": prices[cols], "Open": prices[cols]}, axis=1)

    class Ticker:
        def __init__(self, symbol):
            self.symbol = symbol
            self.info = {"trailingPE": 24.5, "returnOnEquity": 0.31, "earningsGrowth": 0.12, "debtToEquity": 8.0}
            self.news = [
                {
                    "content": {
                        "title": f"{symbol} shares rise after strong quarterly growth",
                        "summary": "Profit growth beat estimates.",
                        "provider": {"displayName": "Reuters"},
                        "canonicalUrl": {"url": f"https://www.reuters.com/{symbol}"},
                        "pubDate": "2026-12-08T10:00:00Z",
                    }
                }
            ]

    fake_yf = types.SimpleNamespace(download=download, Ticker=Ticker)

    def parse(url, agent=None):
        if "rbi.org.in" in url:
            return {
                "entries": [
                    {
                        "title": "Monetary Policy Statement",
                        "summary": "The MPC kept the repo rate unchanged.",
                        "link": "https://www.rbi.org.in/x",
                        "published": "Fri, 05 Dec 2026 10:00:00 GMT",
                    }
                ]
            }
        return {
            "entries": [
                {
                    "title": "Company wins large multi-year deal - Moneycontrol",
                    "source": {"title": "Moneycontrol", "href": "https://www.moneycontrol.com"},
                    "link": "https://news.google.com/rss/articles/abc" + url[-12:],
                    "published": "Wed, 09 Dec 2026 10:00:00 GMT",
                }
            ]
        }

    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)
    monkeypatch.setitem(sys.modules, "feedparser", types.SimpleNamespace(parse=parse))
    monkeypatch.setitem(news._NSE_STATE, "blocked", True)
    monkeypatch.setitem(nse_mcp._STATE, "blocked", True)
    monkeypatch.setattr(loader, "CACHE_PATH", tmp_path / "snap.pkl")
    return prices


def test_live_snapshot_builds_documents(fake_providers):
    snap = loader.load_snapshot(TICKERS)
    assert snap.mode == "live"
    assert set(snap.features) == set(TICKERS)
    kinds = {d.kind for d in snap.documents}
    assert {DocKind.PRICE, DocKind.FUNDAMENTAL, DocKind.NEWS, DocKind.OFFICIAL} <= kinds
    assert BENCHMARK in snap.prices.columns
    result = ResearchDesk().run(snap)
    infy = result.analyses["INFY.NS"].forecast
    assert any(c.category == "fundamental" for c in infy.verified_claims)
    assert not any(e.status is Status.ACCEPTED for e in result.macro_events)  # "unchanged" is not a hike


def test_falls_back_to_last_live_snapshot_then_fixtures(fake_providers, monkeypatch):
    loader.load_snapshot(TICKERS)  # writes the cache

    def broken(*a, **k):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(sys.modules["yfinance"], "download", broken)
    cached = loader.load_snapshot(TICKERS)
    assert cached.mode == "live-cached"
    loader.CACHE_PATH.unlink()
    assert loader.load_snapshot(TICKERS).mode == "offline-fixture"


class FakeLLM:
    """Mimics LLMClient: returns one honest claim, one hallucination, one uncited claim."""

    enabled = True
    engine_name = "gemini:fake"
    model = "fake"

    def __init__(self):
        self.usage = {"calls": 0}

    def generate_json(self, system, prompt):
        self.usage["calls"] += 1
        if "Rewrite the desk's verified findings" in system:
            return {"explanation": "This is a guaranteed winner, you should buy now."}
        m = re.search(r"\[([^\]]+#p\d+)\] \([^)]*\) (\S+ 3-month return was (\S+) versus (\S+) for the NIFTY 50)", prompt)
        assert m, "evidence block should contain the price passage"
        pid, _, own, idx = m.groups()
        return {
            "claims": [
                {"text": f"Over 3 months the 3-month return was {own} versus {idx} for the NIFTY 50.", "citations": [pid], "strength": 0.6},
                {"text": "The 3-month return was 87.65% according to insiders.", "citations": [pid], "strength": 0.9},
                {"text": "Management is excellent.", "citations": [], "strength": 0.9},
            ]
        }


def test_llm_debate_claims_are_verified_and_bad_ones_rejected(snapshot):
    llm = FakeLLM()
    result = ResearchDesk(llm=llm).run(snapshot, deep_dive={"TCS.NS"})
    fc = result.analyses["TCS.NS"].forecast
    assert fc.engine == "gemini 5/5, rules 0/5"  # bull, bear, skeptic + two rebuttals all answered
    assert result.engine == "gemini:fake (5/5 debate tasks)"
    assert llm.usage["calls"] == 5
    llm_ok = [c for c in fc.verified_claims if "Gemini" in c.agent]
    llm_bad = [c for c in fc.rejected_claims if "Gemini" in c.agent]
    assert llm_ok, "the honest, cited claim should survive"
    assert any("87.65" in c.verification_note for c in llm_bad)
    assert any("No citation" in c.verification_note for c in llm_bad)
    other = result.analyses["INFY.NS"].forecast
    assert other.engine == "rule-based"  # LLM only runs for the deep-dive stock


def test_llm_explanation_still_passes_guardrails(baseline):
    text, violations = explain(baseline.forecasts[0], "en", FakeLLM())
    assert "guaranteed" in violations[0] or "promised outcome" in violations
    assert "buy now" not in text.lower()
    assert DISCLAIMER_EN in text
