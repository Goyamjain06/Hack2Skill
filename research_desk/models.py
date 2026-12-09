"""Typed data structures shared by every agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


def utcnow() -> datetime:
    """Timezone-aware current time in UTC."""
    return datetime.now(UTC)


class DocKind(StrEnum):
    """Where a document came from."""

    PRICE = "price"  # computed from market data
    FUNDAMENTAL = "fundamental"  # company metrics from the data provider
    NEWS = "news"
    FILING = "filing"  # exchange filing / corporate announcement
    OFFICIAL = "official"  # regulator / central bank / government release
    SOCIAL = "social"  # social media post, forum, chat forward
    MODEL = "model"  # the desk's own computed statistics (e.g. backtest)


class Status(StrEnum):
    """The Manipulation Guard's decision about a document."""

    ACCEPTED = "ACCEPTED"  # may be used as evidence
    UNVERIFIED = "UNVERIFIED"  # kept out until corroborated
    QUARANTINED = "QUARANTINED"  # hostile content (prompt injection); never shown to the LLM


@dataclass
class Document:
    """One source item (price stats, news, filing, post, ...) with provenance."""

    doc_id: str
    kind: DocKind
    source_name: str
    title: str
    text: str
    ticker: str | None = None  # None = market-wide / macro
    url: str = ""
    published: datetime | None = None
    fetched_at: datetime = field(default_factory=utcnow)
    added_by_user: bool = False

    @property
    def full_text(self) -> str:
        """Title and body together, as reviewed by the guard."""
        if self.text and self.text.strip() != self.title.strip():
            return f"{self.title}. {self.text}" if self.title else self.text
        return self.title or self.text


@dataclass
class Passage:
    """A citable piece of a document, addressed as ``<DOCID>#pN``."""

    passage_id: str  # "<doc_id>#p<n>"
    doc_id: str
    text: str


@dataclass
class GuardVerdict:
    """The guard's decision about one document, with reasons and flags."""

    doc_id: str
    status: Status
    credibility: float
    reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


@dataclass
class Claim:
    """One argument from an agent, with the passages it cites and whether it passed verification."""

    text: str
    stance: str  # "bull" | "bear" | "neutral"
    agent: str
    citations: list[str]
    strength: float = 0.5  # 0..1, agent's own weight
    category: str = "news"  # quant | fundamental | news | filing | macro | model
    verified: bool | None = None
    verification_note: str = ""


@dataclass
class MacroEvent:
    """A policy-rate move found in the feed, with its verification status and recency weight."""

    kind: str  # "rate_hike" | "rate_cut"
    bps: int
    doc_id: str
    passage_id: str
    status: Status
    summary: str
    weight: float = 1.0  # recency weight: markets price news in quickly
    age_days: float = 0.0


@dataclass
class Forecast:
    """The judge's committed, testable probability for one stock, with its reasoning."""

    ticker: str
    name: str
    sector: str
    p_outperform: float
    horizon_days: int
    benchmark: str
    created_at: str
    horizon_end: str
    base_probability: float
    adjustments: list[tuple[str, float]]
    thesis: str
    invalidation: list[str]
    verified_claims: list[Claim]
    rejected_claims: list[Claim]
    held_out_docs: list[str]
    last_price: float | None
    engine: str  # "gemini:<model>" or "rule-based"

    @property
    def direction(self) -> str:
        """``Outperform`` or ``Underperform`` (which side of 50% the forecast is on)."""
        return "Outperform" if self.p_outperform >= 0.5 else "Underperform"

    @property
    def confidence_label(self) -> str:
        """Low / moderate / higher, from the distance to 50%."""
        edge = abs(self.p_outperform - 0.5)
        if edge < 0.05:
            return "Low (close to a coin flip)"
        if edge < 0.10:
            return "Moderate"
        return "Higher (still uncertain)"

    def headline(self) -> str:
        """One-line summary of the forecast."""
        pct = round(self.p_outperform * 100)
        return f"{pct}% probability that {self.name} beats the {self.benchmark} over the next {self.horizon_days} trading days"

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form, used for the downloadable forecasts file."""
        d = asdict(self)
        d["direction"] = self.direction
        d["confidence"] = self.confidence_label
        d["headline"] = self.headline()
        return d


@dataclass
class Position:
    """One paper holding with its size, price and stop-loss."""

    ticker: str
    name: str
    sector: str
    weight: float
    value_inr: float
    price: float
    quantity: int
    stop_loss_price: float
    p_outperform: float


@dataclass
class StressResult:
    """Loss of the paper portfolio in one stress scenario, and whether it fits the budget."""

    name: str
    loss_pct: float  # negative number = loss
    within_limit: bool
    detail: str


@dataclass
class Portfolio:
    """The risk-limited paper portfolio, its stress tests and notes."""

    positions: list[Position]
    cash_inr: float
    capital_inr: float
    metrics: dict[str, float]
    stress_tests: list[StressResult]
    notes: list[str]

    @property
    def gross_exposure(self) -> float:
        """Share of capital invested (the rest is cash)."""
        return sum(p.weight for p in self.positions)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form, used for the downloadable portfolio file."""
        d = asdict(self)
        d["gross_exposure"] = self.gross_exposure
        return d
