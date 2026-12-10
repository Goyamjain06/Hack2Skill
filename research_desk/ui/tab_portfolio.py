"""Paper portfolio tab: positions, sector weights, paper orders, stress tests and downloads."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from research_desk.agents.explainer import portfolio_explainer
from research_desk.config import BENCHMARK_NAME, RiskLimits, symbol
from research_desk.models import Portfolio
from research_desk.ui import charts
from research_desk.ui.resources import get_plan_replay
from research_desk.ui.state import DeskView
from research_desk.ui.summaries import pct, replay_summary, sector_summary


def _metrics(pf: Portfolio) -> None:
    m = st.columns(4)
    m[0].metric("Invested", pct(pf.gross_exposure), help="Share of the virtual capital in paper positions.", border=True)
    m[1].metric("Cash", f"INR {pf.cash_inr:,.0f}", help="At least 10% always stays in cash.", border=True)
    m[2].metric(
        "Expected volatility (yr)",
        pct(pf.metrics.get("expected_volatility", 0.0)),
        help="Typical yearly swing of the portfolio.",
        border=True,
    )
    m[3].metric(
        "Historical Sharpe (1y)",
        f"{pf.metrics.get('hist_sharpe_1y', 0.0):.2f}",
        help=f"{BENCHMARK_NAME}: {pf.metrics.get('benchmark_sharpe_1y', 0.0):.2f}. In-sample replay, not a prediction.",
        border=True,
    )


def _positions(pf: Portfolio) -> None:
    pos = pd.DataFrame(
        [
            {
                "Stock": symbol(p.ticker),
                "Sector": p.sector,
                "Weight": round(p.weight * 100, 1),
                "Paper qty": p.quantity,
                "Price (INR)": p.price,
                "Value (INR)": p.value_inr,
                "Stop-loss (INR)": p.stop_loss_price,
                "P(beat)": pct(p.p_outperform),
            }
            for p in pf.positions
        ]
    )
    st.dataframe(pos, hide_index=True, width="stretch", alt="Paper positions with weights, prices and stop-losses")
    sector_totals = pos.groupby("Sector")["Weight"].sum().sort_values(ascending=False)
    weights = {str(sector): float(weight) for sector, weight in sector_totals.items()}
    summary = sector_summary(weights, 1 - pf.gross_exposure)
    st.altair_chart(charts.sector_chart(weights), width="stretch", alt=summary)
    st.markdown(f"**In words:** {summary}")
    st.caption("Bars: sector weight in % of capital. Dashed line: the 35% sector cap.")
    st.markdown("**Paper orders (simulated, never sent to any broker):**")
    st.code("\n".join(f"PAPER BUY {p.quantity:>5} x {symbol(p.ticker):<11} @ INR {p.price:,.2f}" for p in pf.positions))


def _stress(pf: Portfolio) -> None:
    st.subheader("Stress tests")
    rows = [
        {
            "Scenario": s.name,
            "Portfolio impact": f"{s.loss_pct * 100:+.2f}%",
            "Within 10% budget": "✅ yes" if s.within_limit else "❌ no",
            "Method": s.detail,
        }
        for s in pf.stress_tests
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", alt="Stress-test losses and whether each fits the budget")
    for note in pf.notes:
        st.caption("• " + note)
    st.caption(
        f"Historical max drawdown of today's weights over 1 year: {pf.metrics.get('hist_max_drawdown_1y', 0.0) * 100:.2f}% "
        "(in-sample replay)."
    )


def _replay(view: DeskView) -> None:
    """How the plan would have behaved recently: value against the index, worst fall and stop-losses."""
    st.subheader("📼 Replay: this plan over the last 60 trading days")
    replay = get_plan_replay(view.snapshot.prices, view.result.calibration.k)
    if replay is None:
        st.caption("Not enough price history to replay the plan.")
        return
    limits = RiskLimits()
    m = st.columns(4)
    m[0].metric("Paper plan", pct(replay.plan_return, signed=True), help="Return of the replayed paper portfolio.", border=True)
    m[1].metric(BENCHMARK_NAME, pct(replay.benchmark_return, signed=True), help="Return of the index over the same days.", border=True)
    m[2].metric(
        "Worst fall (drawdown)",
        f"{replay.max_drawdown * 100:.1f}%",
        help=f"Largest peak-to-trough fall of the plan. Limit: {limits.max_drawdown:.0%}.",
        border=True,
    )
    m[3].metric(
        "Stop-losses hit", len(replay.stops), help=f"Positions closed after falling {limits.stop_loss:.0%} from entry.", border=True
    )
    frame = pd.DataFrame({"Paper plan": replay.plan, BENCHMARK_NAME: replay.benchmark}, index=pd.to_datetime(replay.dates))
    summary = replay_summary(replay, limits.max_drawdown)
    st.altair_chart(charts.price_chart(frame), width="stretch", alt=summary)
    st.markdown(f"**In words:** {summary}")
    st.caption(
        f"Walk-forward replay: on each of {len(replay.rebalance_dates)} rebalance dates ({', '.join(replay.rebalance_dates)}) the desk "
        "saw only prices up to that day. It uses the quant forecast only (past news and debates are not stored), today's "
        f"sizing rules and the {limits.stop_loss:.0%} stop-loss at daily closes, with no trading costs. Three holding periods "
        "are a tiny sample: this shows how the risk rules behave, not that the desk can beat the market."
    )
    if replay.stops:
        with st.expander(f"Stop-losses hit in the replay ({len(replay.stops)})"):
            rows = [{"Date": s.date, "Stock": symbol(s.ticker), "Loss at exit": f"{s.loss_pct * 100:+.1f}%"} for s in replay.stops]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", alt="Positions closed by the stop-loss in the replay")


def render(view: DeskView) -> None:
    """Draw the Paper portfolio tab."""
    pf = view.result.portfolio
    st.markdown(portfolio_explainer(pf, view.lang))
    _metrics(pf)
    if pf.positions:
        _positions(pf)
    _stress(pf)
    _replay(view)
    forecasts_json = json.dumps([f.to_dict() for f in view.result.forecasts], indent=2, default=str)
    portfolio_json = json.dumps(pf.to_dict(), indent=2, default=str)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download forecasts (JSON)", forecasts_json, "forecasts.json", "application/json", width="stretch")
    d2.download_button("⬇️ Download paper portfolio (JSON)", portfolio_json, "paper_portfolio.json", "application/json", width="stretch")
