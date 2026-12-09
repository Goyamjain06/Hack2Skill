"""Page header: title, disclaimer, data-mode banner and status chips."""

from __future__ import annotations

import streamlit as st

from research_desk.config import DISCLAIMER_EN, DISCLAIMER_HI, symbol
from research_desk.models import Status
from research_desk.ui.state import DeskView
from research_desk.ui.summaries import pct
from research_desk.ui.text import INTRO

DATA_CHIP = {"live": "🟢 Live NSE data", "live-cached": "🟠 Last live fetch (cached)"}


def render_header(view: DeskView) -> None:
    """Title, disclaimer, where the data came from, and a one-line status of the run."""
    snapshot = view.snapshot
    st.title("🧭 Signal Desk")
    st.markdown(INTRO)
    st.info("⚠️ " + view.tr(DISCLAIMER_EN, DISCLAIMER_HI))
    if snapshot.mode == "live-cached":
        st.warning(f"Live refresh failed, showing the last successful live fetch from {snapshot.fetched_at:%d %b %Y %H:%M} UTC.")
    elif snapshot.mode != "live":
        st.error(
            "Live market data could not be reached, so the desk is showing **SYNTHETIC TEST DATA** "
            "(not real prices or news). " + "; ".join(snapshot.errors[:1])
        )
    else:
        st.caption(f"Live data fetched {snapshot.fetched_at:%d %b %Y %H:%M} UTC · sources listed under ‘How it works’.")

    stats = view.deep_stats
    if stats.llm_ok:
        engine_chip = f"🤖 Gemini {stats.llm_ok}/{stats.llm_tasks} debate tasks ({symbol(view.deep_ticker)})"
    elif view.llm.enabled:
        engine_chip = "⚙️ Rule-based (Gemini unavailable)"
    else:
        engine_chip = "⚙️ Rule-based agents"
    counts = view.guard_counts
    st.markdown(
        f"{DATA_CHIP.get(snapshot.mode, '🔴 Synthetic test data')} &nbsp;·&nbsp; {engine_chip} &nbsp;·&nbsp; "
        f"🛡️ {counts[Status.UNVERIFIED]} held out, {counts[Status.QUARANTINED]} quarantined &nbsp;·&nbsp; "
        f"📎 {pct(view.result.citation_faithfulness)} of claims passed source checks"
    )
