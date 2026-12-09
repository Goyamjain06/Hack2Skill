"""Central configuration for the research desk.

Every limit and assumption lives here so judges can audit the system's
behaviour in one place. Nothing in this file is investment advice.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Market universe
# --------------------------------------------------------------------------
BENCHMARK = "^NSEI"
BENCHMARK_NAME = "NIFTY 50"

#: A sector-diversified slice of large NSE companies. Tickers use the
#: Yahoo Finance ``.NS`` suffix. ``query`` is the phrase used for news search.
UNIVERSE: dict[str, dict[str, str]] = {
    "RELIANCE.NS": {"name": "Reliance Industries", "sector": "Energy", "query": "Reliance Industries"},
    "TCS.NS": {"name": "Tata Consultancy Services", "sector": "IT", "query": "TCS Tata Consultancy Services"},
    "INFY.NS": {"name": "Infosys", "sector": "IT", "query": "Infosys"},
    "HDFCBANK.NS": {"name": "HDFC Bank", "sector": "Financials", "query": "HDFC Bank"},
    "ICICIBANK.NS": {"name": "ICICI Bank", "sector": "Financials", "query": "ICICI Bank"},
    "SBIN.NS": {"name": "State Bank of India", "sector": "Financials", "query": "State Bank of India SBI"},
    "BHARTIARTL.NS": {"name": "Bharti Airtel", "sector": "Telecom", "query": "Bharti Airtel"},
    "ITC.NS": {"name": "ITC", "sector": "FMCG", "query": "ITC Ltd"},
    "HINDUNILVR.NS": {"name": "Hindustan Unilever", "sector": "FMCG", "query": "Hindustan Unilever"},
    "LT.NS": {"name": "Larsen & Toubro", "sector": "Industrials", "query": "Larsen and Toubro"},
    "SUNPHARMA.NS": {"name": "Sun Pharmaceutical", "sector": "Pharma", "query": "Sun Pharma"},
    "MARUTI.NS": {"name": "Maruti Suzuki", "sector": "Auto", "query": "Maruti Suzuki"},
}


def company_name(ticker: str) -> str:
    return UNIVERSE.get(ticker, {}).get("name", ticker)


def sector_of(ticker: str) -> str:
    return UNIVERSE.get(ticker, {}).get("sector", "Other")


_EXTRA_ALIASES = {
    "LT.NS": {"larsen", "l&t", "larsen & toubro", "larsen and toubro"},
    "SBIN.NS": {"sbi", "state bank"},
    "TCS.NS": {"tata consultancy"},
    "HINDUNILVR.NS": {"hul", "hindustan unilever"},
    "BHARTIARTL.NS": {"airtel"},
    "ICICIBANK.NS": {"icici"},
    "HDFCBANK.NS": {"hdfc bank"},
    "SUNPHARMA.NS": {"sun pharma"},
    "MARUTI.NS": {"maruti"},
}


def company_aliases(ticker: str) -> set[str]:
    """Lower-case names a headline might use for this company."""
    meta = UNIVERSE.get(ticker, {})
    name = meta.get("name", "").lower()
    aliases = {ticker.replace(".NS", "").lower(), name} | _EXTRA_ALIASES.get(ticker, set())
    if ticker not in ("LT.NS", "SBIN.NS", "HDFCBANK.NS", "ICICIBANK.NS", "BHARTIARTL.NS") and name:
        aliases.add(name.split()[0])
    return {a for a in aliases if len(a) >= 3}


def mentions_company(text: str, ticker: str) -> bool:
    low = text.lower()
    return any(re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", low) for a in company_aliases(ticker))


# --------------------------------------------------------------------------
# Forecasting
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ForecastConfig:
    horizon_days: int = 20  # ~4 trading weeks
    prob_floor: float = 0.30  # never more confident than 70/30 on a 4-week call
    prob_ceiling: float = 0.70
    max_debate_adjustment: float = 0.05
    max_macro_adjustment: float = 0.06
    backtest_step_days: int = 20


# --------------------------------------------------------------------------
# Risk
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskLimits:
    capital_inr: float = 1_000_000.0  # virtual paper capital
    max_position: float = 0.15  # max weight per stock
    max_sector: float = 0.35  # max weight per sector
    max_gross: float = 0.90  # always keep >= 10% cash
    min_edge: float = 0.02  # only hold names with P(beat) >= 52%
    max_drawdown: float = 0.10  # stress loss / drawdown budget
    stop_loss: float = 0.08  # per-position paper stop
    risk_free_rate: float = 0.06  # annual, assumption used for Sharpe


#: Heuristic 4-week probability shift per +25 bps policy-rate change, by
#: sector. Documented assumption, not a fitted model: rate-sensitive sectors
#: (autos, industrials, lenders) are hurt more; exporters/defensives less.
RATE_SENSITIVITY_PER_25BPS: dict[str, float] = {
    "Auto": -0.015,
    "Industrials": -0.010,
    "Financials": -0.006,
    "Energy": -0.005,
    "Telecom": -0.006,
    "FMCG": -0.004,
    "IT": 0.004,
    "Pharma": 0.004,
    "Other": -0.005,
}

#: Instant price shock per sector for a +50 bps surprise hike (stress test).
RATE_SHOCK_50BPS: dict[str, float] = {
    "Auto": -0.04,
    "Industrials": -0.03,
    "Financials": -0.03,
    "Energy": -0.02,
    "Telecom": -0.02,
    "FMCG": -0.015,
    "IT": 0.005,
    "Pharma": 0.0,
    "Other": -0.02,
}


# --------------------------------------------------------------------------
# LLM
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LLMConfig:
    #: Tried in order until one works. Override with GEMINI_MODEL.
    models: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            m
            for m in (
                os.getenv("GEMINI_MODEL", "").strip(),
                "gemini-3.5-flash-lite",  # fast and cheap: the desk's JSON tasks are short
                "gemini-3.5-flash",
            )
            if m
        )
    )
    temperature: float = 0.2
    max_output_tokens: int = 4096
    timeout_ms: int = 90_000
    thinking_level: str = "LOW"  # short structured answers do not need deep reasoning


DISCLAIMER_EN = (
    "Educational research only — not investment advice. Forecasts are "
    "probabilities, not promises; markets can fall and you can lose money. "
    "All trades shown are paper trades with virtual money. Talk to a "
    "SEBI-registered adviser before investing."
)

DISCLAIMER_HI = (
    "यह केवल शिक्षा के लिए रिसर्च है — निवेश सलाह नहीं। अनुमान संभावनाएँ हैं, "
    "वादे नहीं; बाज़ार गिर सकता है और पैसा डूब सकता है। दिखाए गए सभी सौदे "
    "काल्पनिक (पेपर) पैसे से हैं। निवेश से पहले SEBI-रजिस्टर्ड सलाहकार से बात करें।"
)
