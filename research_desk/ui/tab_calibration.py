"""Calibration tab: out-of-sample Brier score and the reliability chart."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from research_desk.ui import charts
from research_desk.ui.state import DeskView
from research_desk.ui.summaries import calibration_summary


def render(view: DeskView) -> None:
    """Draw the Calibration tab."""
    cal = view.result.calibration
    st.markdown(
        "A forecast is only useful if its probabilities mean something. The desk backtests its quant signal on past "
        "prices (walk-forward: features use only data available at the time) and measures the **Brier score** — the "
        "average squared gap between the forecast probability and what happened (lower is better; always saying 50% scores 0.250)."
    )
    k = st.columns(4)
    k[0].metric("Brier score (out-of-sample)", f"{cal.brier_model:.4f}", help="Lower is better.", border=True)
    k[1].metric("Coin-flip Brier", f"{cal.brier_coinflip:.4f}", help="Score of always forecasting 50%.", border=True)
    k[2].metric("Skill vs coin flip", f"{cal.skill * 100:+.1f}%", help="Positive means better than a coin flip.", border=True)
    k[3].metric("Shrinkage k", f"{cal.k:.2f}", help="0 = always 50%; 1 = raw signal", border=True)
    st.caption(f"{cal.note} Train samples: {cal.n_train}, test samples: {cal.n_test}, directional hit rate: {cal.hit_rate:.0%}.")
    if not cal.bins:
        return
    summary = calibration_summary(cal.bins)
    st.altair_chart(charts.calibration_chart(cal.bins), width="stretch", alt=summary)
    st.markdown(f"**In words:** {summary}")
    st.caption(
        "Bars: how often stocks in each signal bucket actually beat the NIFTY 50 over the next 4 weeks (out-of-sample). "
        "Diamonds: the probability the desk would have forecast. Dashed line: 50%. If the bars barely rise from Q1 to Q5, "
        "the signal is weak, and the desk keeps its forecasts close to 50%."
    )
    with st.expander("Show the chart's numbers as a table"):
        table = pd.DataFrame(cal.bins).rename(columns={"bucket": "Bucket", "n": "Past calls"})
        table["Forecast %"] = (table.pop("p_mean") * 100).round(1)
        table["Observed % beat index"] = (table.pop("observed") * 100).round(1)
        st.dataframe(table, hide_index=True, width="stretch", alt="Forecast versus observed share by signal bucket")
