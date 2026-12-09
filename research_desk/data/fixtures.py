"""Synthetic offline fixtures.

Used ONLY for automated tests and as a clearly-labelled fallback when live
data cannot be reached. Prices are seeded random walks and headlines are
invented; the UI shows a banner whenever this data is in use. Nothing here
describes real companies' performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research_desk.config import BENCHMARK, UNIVERSE, company_name
from research_desk.data.store import make_doc_id
from research_desk.models import DocKind, Document

FIXTURE_SOURCE = "Synthetic Fixture Wire"


def synthetic_prices(tickers: list[str], days: int = 520, seed: int = 7) -> pd.DataFrame:
    """Deterministic random-walk prices for offline tests (clearly labelled synthetic in the app)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    market = rng.normal(0.0004, 0.009, days)
    data = {BENCHMARK: 22000 * np.exp(np.cumsum(market))}
    for i, t in enumerate(tickers):
        beta = 0.7 + 0.05 * (i % 8)
        drift = rng.normal(0.0002, 0.0004)
        idio = rng.normal(drift, 0.012 + 0.001 * (i % 5), days)
        data[t] = (500 + 150 * i) * np.exp(np.cumsum(beta * market + idio))
    return pd.DataFrame(data, index=dates)


_TEMPLATES = [
    ("{name} reports steady quarterly revenue growth and improved margins", "positive"),
    ("{name} faces margin pressure as input costs rise", "negative"),
    ("{name} board approves dividend; management maintains guidance", "positive"),
    ("Analysts see mixed outlook for {name} amid sector slowdown", "negative"),
]


def synthetic_news(tickers: list[str], seed: int = 11) -> list[Document]:
    """A few deterministic, clearly synthetic headlines per stock for offline tests."""
    rng = np.random.default_rng(seed)
    docs: list[Document] = []
    for t in tickers:
        for j in rng.choice(len(_TEMPLATES), size=2, replace=False):
            title = _TEMPLATES[j][0].format(name=company_name(t)) + " [synthetic test headline]"
            docs.append(
                Document(
                    doc_id=make_doc_id(DocKind.NEWS, t, f"fixture:{t}:{j}"),
                    kind=DocKind.NEWS,
                    source_name=FIXTURE_SOURCE,
                    title=title,
                    text=title,
                    ticker=t,
                    url="",
                )
            )
    return docs


def synthetic_fundamentals(ticker: str) -> dict[str, float]:
    """Deterministic fundamentals for offline tests."""
    i = list(UNIVERSE).index(ticker) if ticker in UNIVERSE else 0
    return {
        "Trailing P/E": 18.0 + 3.5 * (i % 7),
        "Return on equity": 0.10 + 0.02 * (i % 6),
        "Debt/Equity": 20.0 + 15.0 * (i % 4),
        "Earnings growth (YoY)": -0.05 + 0.04 * (i % 5),
    }
