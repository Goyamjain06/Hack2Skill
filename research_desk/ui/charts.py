"""Altair charts. Colours come from the colour-blind-safe Okabe–Ito palette and every
bar is also labelled in text (arrow + value), so no chart relies on colour alone.
Label text takes its colour from the active Streamlit theme, so charts read well in light and dark mode.
The tabs pass each chart's one-line text summary to Streamlit as its accessible name."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import altair as alt
import pandas as pd

from research_desk.config import BENCHMARK, BENCHMARK_NAME, symbol

#: Trading days shown in the price chart (about six months).
PRICE_CHART_DAYS = 126
#: Okabe–Ito colours: distinguishable with the common forms of colour blindness.
BLUE = "#0072B2"
VERMILLION = "#D55E00"


def forecast_chart(rows: list[dict[str, Any]]) -> alt.LayerChart:
    """Diverging bars: points above or below a 50% coin flip, sorted strongest first."""
    df = pd.DataFrame(rows)
    order = df.sort_values("Points vs coin flip", ascending=False)["Stock"].tolist()
    y = alt.Y("Stock:N", sort=order, title=None)
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("Points vs coin flip:Q", title="Percentage points above / below 50% (coin flip)", scale=alt.Scale(domain=[-20, 20])),
            y=y,
            color=alt.Color(
                "Lean:N",
                scale=alt.Scale(domain=["Outperform", "Underperform"], range=[BLUE, VERMILLION]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Company", alt.Tooltip("Probability:Q", format=".0%"), "Lean"],
        )
    )
    # Each label takes its bar's colour (and is bold), so it stays readable on light and dark backgrounds.
    lean_colour = alt.Color("Lean:N", scale=alt.Scale(domain=["Outperform", "Underperform"], range=[BLUE, VERMILLION]), legend=None)
    text = {"x": alt.X("Points vs coin flip:Q"), "y": y, "text": alt.Text("Label:N"), "color": lean_colour}
    above = (
        alt.Chart(df).transform_filter("datum['Points vs coin flip'] >= 0").mark_text(align="left", dx=5, fontSize=13, fontWeight="bold")
    )
    below = (
        alt.Chart(df).transform_filter("datum['Points vs coin flip'] < 0").mark_text(align="right", dx=-5, fontSize=13, fontWeight="bold")
    )
    labels = alt.layer(above.encode(**text), below.encode(**text))
    return (bars + labels).properties(height=34 * len(df) + 40)


def sector_chart(weights: Mapping[str, float]) -> alt.LayerChart:
    """Horizontal bars of sector weight (percent of capital), each labelled with its value."""
    df = pd.DataFrame({"Sector": list(weights), "Weight (%)": list(weights.values())})
    y = alt.Y("Sector:N", sort="-x", title=None)
    bars = (
        alt.Chart(df)
        .mark_bar(color=BLUE, cornerRadius=3)
        .encode(
            x=alt.X("Weight (%):Q", title="Weight (% of capital)", scale=alt.Scale(domain=[0, 40])),
            y=y,
            tooltip=["Sector", alt.Tooltip("Weight (%):Q", format=".1f")],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=5, fontSize=13, fontWeight="bold", color=BLUE)
        .encode(x="Weight (%):Q", y=y, text=alt.Text("Weight (%):Q", format=".1f"))
    )
    cap = alt.Chart(pd.DataFrame({"cap": [35]})).mark_rule(strokeDash=[4, 4], color=VERMILLION).encode(x="cap:Q")
    return (bars + labels + cap).properties(height=34 * len(df) + 40)


def calibration_chart(bins: list[dict[str, Any]]) -> alt.LayerChart:
    """Observed share that beat the index (bars) versus the forecast (dots), by signal quintile."""
    rel = pd.DataFrame(bins)
    rel["Observed % that beat the index"] = rel["observed"] * 100
    rel["Forecast %"] = rel["p_mean"] * 100
    base = alt.Chart(rel).encode(
        x=alt.X("bucket:N", title="Signal strength (Q1 = weakest, Q5 = strongest)", sort=None, axis=alt.Axis(labelAngle=0))
    )
    observed = base.mark_bar(color=BLUE, opacity=0.85).encode(
        y=alt.Y("Observed % that beat the index:Q", scale=alt.Scale(domain=[0, 100]), title="% of past calls"),
        tooltip=[
            "bucket",
            "n",
            alt.Tooltip("Observed % that beat the index:Q", format=".1f"),
            alt.Tooltip("Forecast %:Q", format=".1f"),
        ],
    )
    # Value labels sit inside the foot of each bar, so they never collide with the forecast markers.
    observed_labels = base.mark_text(dy=-10, fontSize=12, color="white", fontWeight="bold").encode(
        y=alt.datum(0), text=alt.Text("Observed % that beat the index:Q", format=".0f")
    )
    forecast = base.mark_point(color=VERMILLION, size=110, filled=True, shape="diamond", stroke="white", strokeWidth=1.2, opacity=1).encode(
        y="Forecast %:Q"
    )
    coin_flip = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(strokeDash=[4, 4], color=VERMILLION).encode(y="y:Q")
    return (observed + observed_labels + forecast + coin_flip).properties(height=320)


def rebased_prices(prices: pd.DataFrame, ticker: str, days: int = PRICE_CHART_DAYS) -> pd.DataFrame:
    """Closes of one stock and the index over the last ``days`` sessions, both rebased to start at 100.

    Returns an empty frame when the stock has fewer than two usable closes.
    """
    if ticker not in prices.columns:
        return pd.DataFrame()
    columns = [c for c in (ticker, BENCHMARK) if c in prices.columns]
    frame = prices[columns].astype(float).dropna(subset=[ticker]).ffill().tail(days).dropna()
    if len(frame) < 2:
        return pd.DataFrame()
    rebased = frame / frame.iloc[0] * 100
    return rebased.rename(columns={ticker: symbol(ticker), BENCHMARK: BENCHMARK_NAME})


def price_chart(rebased: pd.DataFrame) -> alt.Chart:
    """Stock versus index, both starting at 100. The index line is dashed, so colour is not needed to tell them apart."""
    names = [str(c) for c in rebased.columns]
    long = rebased.rename_axis("Date").reset_index().melt("Date", var_name="Series", value_name="Value")
    legend = alt.Legend(orient="bottom", title=None, symbolStrokeWidth=3, symbolSize=400)
    return (
        alt.Chart(long)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("Date:T", title=None, axis=alt.Axis(format="%d %b", labelOverlap=True)),
            y=alt.Y("Value:Q", title="Value of 100 invested at the start", scale=alt.Scale(zero=False)),
            color=alt.Color("Series:N", scale=alt.Scale(domain=names, range=[BLUE, VERMILLION][: len(names)]), legend=legend),
            strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=names, range=[[1, 0], [6, 4]][: len(names)]), legend=legend),
            tooltip=[alt.Tooltip("Date:T"), "Series", alt.Tooltip("Value:Q", format=".1f")],
        )
        .properties(height=300)
    )
