"""Cached, shared resources: secrets, the Gemini client, market data and the calibration."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from research_desk.agents.llm import LLMClient
from research_desk.backtest import PlanReplay, replay_plan
from research_desk.config import CACHE_TTL_SECONDS
from research_desk.data.loader import MarketSnapshot, load_snapshot
from research_desk.forecasting import CalibrationReport, calibrate


def secret(name: str) -> str:
    """Value from Streamlit Secrets, else the environment, else ``""``. Never logged or displayed."""
    try:
        value = st.secrets.get(name, "")
    except Exception:  # no secrets file at all
        value = ""
    return str(value or os.getenv(name, ""))


def gemini_key() -> str:
    """The Gemini API key, if one is configured."""
    return secret("GEMINI_API_KEY") or secret("GOOGLE_API_KEY")


@st.cache_resource(show_spinner=False)
def get_llm(api_key: str) -> LLMClient:
    """One Gemini client per key for the whole app; it caches identical prompts."""
    return LLMClient(api_key=api_key or None)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def get_snapshot(tickers: tuple[str, ...], prefer_live: bool) -> MarketSnapshot:
    """Prices, fundamentals and documents for the chosen stocks (live, cached live, or synthetic)."""
    return load_snapshot(list(tickers), prefer_live=prefer_live)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def get_calibration(prices: pd.DataFrame) -> CalibrationReport:
    """Walk-forward calibration of the quant signal on these prices."""
    return calibrate(prices)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def get_plan_replay(prices: pd.DataFrame, k: float) -> PlanReplay | None:
    """Walk-forward replay of the plan on these prices (``None`` when history is too short)."""
    return replay_plan(prices, k)


def clear_data_caches() -> None:
    """Force the next run to fetch fresh data."""
    get_snapshot.clear()
    get_calibration.clear()
    get_plan_replay.clear()
