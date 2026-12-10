"""Signal Desk — Streamlit entry point.

Run locally:  streamlit run app.py
Set GEMINI_API_KEY in .streamlit/secrets.toml (or the environment) to enable the
Gemini debate and explanations; without it the desk runs fully rule-based.
The UI itself lives in ``research_desk/ui`` (one small module per tab).
"""

from __future__ import annotations

import streamlit as st

from research_desk.config import symbol
from research_desk.pipeline import DeskResult, ResearchDesk
from research_desk.ui import state, tab_calibration, tab_deep, tab_desk, tab_feed, tab_how, tab_portfolio
from research_desk.ui.header import render_header
from research_desk.ui.resources import gemini_key, get_calibration, get_llm, get_snapshot
from research_desk.ui.sidebar import render_engine_status, render_sidebar
from research_desk.ui.state import DeskView
from research_desk.ui.summaries import guard_counts
from research_desk.ui.text import TAB_LABELS
from research_desk.ui.theme import inject_css, render_footer

TABS = (tab_desk, tab_deep, tab_feed, tab_portfolio, tab_calibration, tab_how)


def main() -> None:
    """Fetch data, run the desk for this session's feed, and draw every tab."""
    st.set_page_config(page_title="Signal Desk — AI research desk", page_icon="🧭", layout="wide")
    inject_css()
    state.init_state()
    choices = render_sidebar()
    if not choices.tickers:
        st.warning("Select at least one stock in the sidebar.")
        st.stop()

    llm = get_llm(gemini_key())
    with st.spinner("Fetching live NSE data and news…"):
        snapshot = get_snapshot(tuple(choices.tickers), choices.prefer_live)
    calibration = get_calibration(snapshot.prices)
    if not snapshot.tickers:
        st.error("No stock could be analysed right now (the data provider returned no usable prices). Try ‘Refresh live data’ in a minute.")
        st.stop()
    selected = st.session_state.get("deep_ticker")
    deep_ticker = selected if selected in snapshot.tickers else snapshot.tickers[0]

    desk = ResearchDesk(llm=llm if llm.enabled else None, limits=choices.limits)
    with st.spinner("Agents are researching, debating and checking citations…"):
        result: DeskResult = desk.run(snapshot, state.feed(), deep_dive={deep_ticker}, calibration=calibration)

    view = DeskView(
        result=result,
        snapshot=snapshot,
        llm=llm,
        lang=choices.lang,
        deep_ticker=deep_ticker,
        guard_counts=guard_counts(v.status for v in result.verdicts.values()),
    )
    render_engine_status(choices.engine_box, llm, view.deep_stats, symbol(deep_ticker))
    render_header(view)
    for tab, module in zip(st.tabs(TAB_LABELS), TABS, strict=True):
        with tab:
            module.render(view)
    render_footer()


main()
