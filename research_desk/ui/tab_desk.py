"""Desk tab: headline metrics, what changed, the forecast chart and the forecast table."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from research_desk.config import BENCHMARK_NAME, symbol
from research_desk.models import Status
from research_desk.ui import charts, state
from research_desk.ui.state import DeskView
from research_desk.ui.summaries import change_rows, forecast_rows, forecast_summary, pct
from research_desk.ui.text import GLOSSARY_EN, GLOSSARY_HI


def _what_changed(view: DeskView) -> None:
    change = state.last_change()
    if not change:
        return
    after = {t: a.forecast.p_outperform for t, a in view.result.analyses.items()}
    rows = change_rows(change["before"], after)
    st.subheader("What changed after the last feed item")
    st.caption(f"Item: {change['title']}")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", alt="Forecasts that moved after the last feed item")
    else:
        st.success("No forecast moved: the desk did not act on this item (see the Live feed tab for why).")


def _forecast_table(view: DeskView) -> None:
    table = pd.DataFrame(
        [
            {
                "Stock": symbol(a.forecast.ticker),
                "Company": a.forecast.name,
                "Sector": a.forecast.sector,
                "P(beat NIFTY)": a.forecast.p_outperform,
                "Lean": a.forecast.direction,
                "Confidence": a.forecast.confidence_label,
                "Verified claims": len(a.forecast.verified_claims),
                "Rejected claims": len(a.forecast.rejected_claims),
                "Held out": len(a.forecast.held_out_docs),
                "Engine": a.forecast.engine,
            }
            for a in view.result.analyses.values()
        ]
    ).sort_values("P(beat NIFTY)", ascending=False)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        alt="Forecast, confidence and evidence counts for every stock",
        column_config={"P(beat NIFTY)": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0)},
    )


def render(view: DeskView) -> None:
    """Draw the Desk tab."""
    result, counts = view.result, view.guard_counts
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stocks covered", len(result.analyses), border=True)
    c2.metric(
        "Citation faithfulness", pct(result.citation_faithfulness), help="Share of agent claims that passed source checks.", border=True
    )
    c3.metric("Items held out", counts[Status.UNVERIFIED], help="Rumours, hype, unverified allegations", border=True)
    c4.metric("Attacks quarantined", counts[Status.QUARANTINED], help="Documents with hidden instructions for AI", border=True)

    _what_changed(view)

    with st.expander(view.tr("👋 New to investing? Read this first", "👋 निवेश में नए हैं? पहले यह पढ़ें")):
        st.markdown(view.tr(GLOSSARY_EN, GLOSSARY_HI))

    accepted_macro = [e for e in result.macro_events if e.status is Status.ACCEPTED]
    if accepted_macro:
        st.warning(
            "**Verified macro event applied:** "
            + " | ".join(f"{e.kind.replace('_', ' ')} {e.bps} bps — {e.summary[:120]}" for e in accepted_macro)
        )

    st.subheader(f"Forecasts: probability of beating the {BENCHMARK_NAME} over the next 4 weeks")
    forecasts = result.forecasts
    summary = forecast_summary(forecasts)
    st.altair_chart(charts.forecast_chart(forecast_rows(forecasts)), width="stretch", alt=summary)
    st.markdown(f"**In words:** {summary}")
    st.caption(
        "Blue bars (▲) lean towards beating the index, orange bars (▼) towards lagging it. Most bars are short on "
        "purpose: over four weeks, nobody can honestly be very sure."
    )
    _forecast_table(view)
    st.caption(
        "Probabilities are deliberately kept between 30% and 70%: four-week stock moves are noisy, and an honest "
        "forecaster should not sound more certain than the evidence allows."
    )
