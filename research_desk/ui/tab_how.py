"""How it works tab: pipeline diagram (with a text alternative), requirements and data sources."""

from __future__ import annotations

import streamlit as st

from research_desk.ui.state import DeskView
from research_desk.ui.text import PIPELINE_DOT, PIPELINE_TEXT, REQUIREMENTS_TABLE


def render(view: DeskView) -> None:
    """Draw the How it works tab."""
    result = view.result
    st.graphviz_chart(PIPELINE_DOT, alt=PIPELINE_TEXT)
    st.caption("Agent pipeline: data flows left to right; only vetted evidence reaches the analysts.")
    st.markdown(PIPELINE_TEXT)
    st.markdown(REQUIREMENTS_TABLE)
    st.markdown("**Data sources used**")
    for source in result.sources:
        st.markdown(f"- {source}")
    st.markdown(
        f"**AI engine:** {result.engine}. Probabilities and position sizes are always computed by transparent code, "
        "never by the language model, so no document can talk the desk into a 99% call."
    )
    st.caption(f"Run time: {result.timings.get('total_s', 0):.2f}s · documents reviewed: {len(result.store)}")
