"""Deep dive tab: one stock's forecast, plain-language explanation, judge steps and the debate."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from research_desk.agents.explainer import explain
from research_desk.config import BENCHMARK_NAME, UNIVERSE, symbol
from research_desk.data.store import DocumentStore
from research_desk.models import Claim
from research_desk.pipeline import TickerAnalysis
from research_desk.ui import charts
from research_desk.ui.speech import LABELS, speech_widget_html
from research_desk.ui.state import DeskView
from research_desk.ui.summaries import judge_steps, pct, performance_summary
from research_desk.ui.text import AGENT_ICON, STANCE_ICON, STANCE_WORD, STATUS_BADGE


def speak_button(text: str, lang: str) -> None:
    """Keyboard-operable Listen / Stop buttons that read ``text`` aloud in the browser."""
    st.iframe(speech_widget_html(text, lang), height=60, alt=LABELS["hi" if lang == "hi" else "en"]["frame"])


def _claim_card(claim: Claim, store: DocumentStore) -> None:
    with st.container(border=True):
        icon = "✅" if claim.verified else "❌"
        status = "verified" if claim.verified else "refused"
        cites = html.escape(", ".join(claim.citations) or "nothing")
        st.markdown(
            f"{icon} {STANCE_ICON[claim.stance]} {html.escape(claim.text)}  \n"
            f"<small>{html.escape(claim.agent)} · {STANCE_WORD[claim.stance]} · {status} · cites {cites}</small>",
            unsafe_allow_html=True,
        )
        with st.expander("Sources & check", expanded=False):
            st.caption(claim.verification_note)
            for pid in claim.citations:
                passage = store.get_passage(pid)
                doc = store.doc_of_passage(pid)
                if passage and doc:
                    link = f" — [open source]({doc.url})" if doc.url.startswith("http") else ""
                    st.markdown(f"**[{pid}]** _{doc.source_name}_{link}  \n> {passage.text}")


def _summary_and_explanation(view: DeskView, analysis: TickerAnalysis) -> None:
    fc = analysis.forecast
    left, right = st.columns([1, 2])
    with left, st.container(border=True):
        st.metric(
            f"P({symbol(fc.ticker)} beats {BENCHMARK_NAME}, 4 weeks)",
            pct(fc.p_outperform),
            delta=f"{(fc.p_outperform - 0.5) * 100:+.1f} pts vs coin flip",
        )
        st.progress(fc.p_outperform, text=f"{fc.direction} · confidence: {fc.confidence_label}")
        st.write(f"**Forecast window:** until {fc.horizon_end}")
        st.write(f"**Engine:** {fc.engine}")
        if fc.last_price:
            st.write(f"**Last close:** INR {fc.last_price:,.2f}")
    with right, st.container(border=True):
        st.markdown("#### " + view.tr("💬 Explained simply", "💬 आसान भाषा में"))
        explanation, notes = explain(fc, view.lang, view.llm if view.llm.enabled else None)
        st.markdown(explanation)
        speak_button(explanation, view.lang)
        if notes:
            st.caption(f"Checks applied: {'; '.join(notes)}")


def _price_history(view: DeskView) -> None:
    rebased = charts.rebased_prices(view.snapshot.prices, view.deep_ticker)
    summary = performance_summary(rebased)
    st.subheader(f"📉 Price vs {BENCHMARK_NAME}: last 6 months")
    if not rebased.empty:
        st.altair_chart(charts.price_chart(rebased), width="stretch", alt=summary)
    st.markdown(f"**In words:** {summary}")
    st.caption(
        "Both lines start at 100, so the gap between them is the stock's lead or lag. The index line is dashed. "
        "Past returns are context, not a prediction."
    )


def _debate(analysis: TickerAnalysis, store: DocumentStore) -> None:
    st.subheader("🗣️ The debate")
    st.caption("✅ = passed the citation check and was used · ❌ = refused (reason under ‘Sources & check’)")
    for col, agent in zip(st.columns(3), ("Bull", "Bear", "Skeptic"), strict=True):
        with col:
            st.markdown(f"#### {AGENT_ICON[agent]} {agent}")
            claims = analysis.debate.get(agent, [])
            if not claims:
                st.caption("No argument met the evidence bar.")
            for claim in claims:
                _claim_card(claim, store)


def _kept_out(analysis: TickerAnalysis) -> None:
    fc = analysis.forecast
    if fc.rejected_claims:
        with st.expander(f"❌ {len(fc.rejected_claims)} claim(s) the desk refused to make"):
            for c in fc.rejected_claims:
                st.markdown(f"- **{c.agent}:** {c.text}  \n  _Reason: {c.verification_note}_")
    if analysis.pack.held_out:
        with st.expander(f"🛡️ {len(analysis.pack.held_out)} item(s) kept out of this analysis"):
            for doc, verdict in analysis.pack.held_out:
                st.markdown(f"- {STATUS_BADGE[verdict.status]} — **{html.escape(doc.title[:140])}** ({doc.source_name})")
                for reason in verdict.reasons[1:]:
                    st.caption(reason)


def render(view: DeskView) -> None:
    """Draw the Deep dive tab for the selected stock."""
    st.selectbox(
        "Choose a stock",
        view.available,
        index=view.available.index(view.deep_ticker),
        key="deep_ticker",
        format_func=lambda t: f"{symbol(t)} — {UNIVERSE.get(t, {}).get('name', t)}",
        help="Gemini (when configured) runs the full debate for this stock; the others use the rule-based agents.",
    )
    analysis = view.result.analyses[view.deep_ticker]
    fc = analysis.forecast
    _summary_and_explanation(view, analysis)
    _price_history(view)

    st.subheader("⚖️ How the judge got there")
    st.dataframe(pd.DataFrame(judge_steps(fc)), hide_index=True, width="stretch", alt="Steps from a 50% coin flip to the final probability")
    st.markdown(f"**Judge's thesis:** {fc.thesis}")

    _debate(analysis, view.result.store)
    _kept_out(analysis)

    st.markdown("**🔄 What would change our mind:**")
    for line in fc.invalidation:
        st.markdown(f"- {line}")
