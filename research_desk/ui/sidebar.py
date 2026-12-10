"""Sidebar: language, stock selection, data mode, AI engine status and risk limits."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from research_desk.agents.debate import DebateStats
from research_desk.agents.llm import LLMClient
from research_desk.config import DISCLAIMER_EN, DISCLAIMER_HI, UNIVERSE, RiskLimits, offline_mode, symbol
from research_desk.ui.resources import clear_data_caches


@dataclass(frozen=True)
class SidebarChoices:
    """What the user picked in the sidebar."""

    lang: str
    tickers: list[str]
    prefer_live: bool
    limits: RiskLimits
    engine_box: DeltaGenerator


def render_sidebar() -> SidebarChoices:
    """Draw the sidebar and return the user's choices."""
    with st.sidebar:
        st.header("🧭 Signal Desk")
        lang_label = st.radio(
            "Explanation language / भाषा",
            ["English", "हिंदी"],
            horizontal=True,
            help="Language of the plain-language explanation and the voice read-out. / व्याख्या और आवाज़ की भाषा।",
        )
        lang = "hi" if lang_label == "हिंदी" else "en"
        tickers = st.multiselect(
            "Stocks covered (NSE)",
            options=list(UNIVERSE),
            default=list(UNIVERSE),
            format_func=symbol,
            help="The desk forecasts each selected stock against the NIFTY 50.",
        )
        prefer_live = st.toggle(
            "Use live market data",
            value=not offline_mode(),
            help="Off = synthetic offline fixtures (for testing only).",
        )
        if st.button("🔄 Refresh live data", width="stretch", help="Fetch prices and news again instead of using the 30-minute cache."):
            clear_data_caches()
            st.rerun()
        st.divider()
        engine_box = st.empty()  # filled after the desk has run, so it reports what actually happened
        limits = RiskLimits()
        with st.expander("Risk limits (paper portfolio)"):
            st.write(
                f"- Virtual capital: INR {limits.capital_inr:,.0f}\n"
                f"- Max per stock: {limits.max_position:.0%}\n"
                f"- Max per sector: {limits.max_sector:.0%}\n"
                f"- Min cash: {1 - limits.max_gross:.0%}\n"
                f"- Drawdown / stress budget: {limits.max_drawdown:.0%}\n"
                f"- Paper stop-loss: {limits.stop_loss:.0%}"
            )
        st.caption("🌙 Dark mode: the app follows your system setting. To switch, open the ⋮ menu (top right) → Settings.")
        st.caption(DISCLAIMER_HI if lang == "hi" else DISCLAIMER_EN)
    return SidebarChoices(lang, tickers, prefer_live, limits, engine_box)


def render_engine_status(box: DeltaGenerator, llm: LLMClient, stats: DebateStats, deep_symbol: str) -> None:
    """Say truthfully which engine produced this run's debate."""
    with box.container():
        if not llm.enabled:
            st.info("AI engine: rule-based agents (add GEMINI_API_KEY to enable the Gemini debate)")
        elif stats.llm_ok:
            st.success(
                f"AI engine: Gemini ({llm.model}) answered {stats.llm_ok}/{stats.llm_tasks} debate tasks for "
                f"{deep_symbol}; the other stocks use the rule-based agents."
            )
        else:
            st.warning(
                "Gemini is configured but gave no usable answer this run, so every agent used its rule-based version. "
                f"Last error: {llm.last_error[:160] or 'none recorded'}"
            )
        usage = llm.usage
        if usage.get("calls") or usage.get("failures"):
            st.caption(
                f"Gemini usage for this app (all visitors) since it started: {usage['calls']} calls · "
                f"{usage['cached']} cached · {usage['failures']} failed attempts · "
                f"tokens in/out {usage['input_tokens']:,}/{usage['output_tokens']:,}"
            )
