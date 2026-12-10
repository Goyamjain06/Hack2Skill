"""Per-browser-session state and the context every tab renders from.

The live feed lives in ``st.session_state``, so items one judge adds never
appear in another judge's session.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st

from research_desk.agents.debate import DebateStats
from research_desk.agents.llm import LLMClient
from research_desk.config import MAX_FEED_ITEMS
from research_desk.data.loader import MarketSnapshot
from research_desk.models import Document, Status
from research_desk.pipeline import DeskResult


def init_state() -> None:
    """Create the session keys on first load."""
    st.session_state.setdefault("feed", [])
    st.session_state.setdefault("last_change", None)


def feed() -> list[Document]:
    """Items this session added to the live feed."""
    items: list[Document] = st.session_state["feed"]
    return items


def feed_is_full() -> bool:
    """True when this session already added the maximum number of items."""
    return len(feed()) >= MAX_FEED_ITEMS


def add_to_feed(docs: list[Document], title: str, result: DeskResult) -> None:
    """Append items and remember every forecast before the change, for the "What changed" table."""
    before = {t: a.forecast.p_outperform for t, a in result.analyses.items()}
    st.session_state["feed"] = feed() + docs
    st.session_state["last_change"] = {"title": title, "before": before, "doc_ids": [d.doc_id for d in docs]}


def clear_feed() -> None:
    """Remove every item this session added."""
    st.session_state["feed"] = []
    st.session_state["last_change"] = None


def last_change() -> dict[str, Any] | None:
    """The most recent feed change: its title, the added document ids and the forecasts before it."""
    change: dict[str, Any] | None = st.session_state.get("last_change")
    return change


@dataclass(frozen=True)
class DeskView:
    """Everything a tab needs to render one run of the desk."""

    result: DeskResult
    snapshot: MarketSnapshot
    llm: LLMClient
    lang: str
    deep_ticker: str
    guard_counts: dict[Status, int]

    @property
    def available(self) -> list[str]:
        """Stocks that could be analysed in this run."""
        return self.snapshot.tickers

    @property
    def deep_stats(self) -> DebateStats:
        """Who produced the debate for the deep-dive stock (Gemini and/or rules)."""
        return self.result.analyses[self.deep_ticker].debate_stats

    def tr(self, english: str, hindi: str) -> str:
        """Pick the text for the chosen explanation language."""
        return hindi if self.lang == "hi" else english
