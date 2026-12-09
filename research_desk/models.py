"""Typed data structures shared by every agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, UTC
from enum import StrEnum
from typing import Any


def utcnow() -> datetime:
    return datetime.now(UTC)


class DocKind(StrEnum):
    PRICE = "price"  # computed from market data
    FUNDAMENTAL = "fundamental"  # company metrics from the data provider
    NEWS = "news"
    FILING = "filing"  # exchange filing / corporate announcement
    OFFICIAL = "official"  # regulator / central bank / government release
    SOCIAL = "social"  # social media post, forum, chat forward
    MODEL = "model"  # the desk's own computed statistics (e.g. backtest)


class Status(StrEnum):
    ACCEPTED = "ACCEPTED"  # may be used as evidence
    UNVERIFIED = "UNVERIFIED"  # kept out until corroborated
    QUARANTINED = "QUARANTINED"  # hostile content (prompt injection); never shown to the LLM


@dataclass
class Document:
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
        if self.text and self.text.strip() != self.title.strip():
            return f"{self.title}. {self.text}" if self.title else self.text
        return self.title or self.text


@dataclass
class Passage:
    passage_id: str  # "<doc_id>#p<n>"
    doc_id: str
    text: str


@dataclass
class GuardVerdict:
    doc_id: str
    status: Status
    credibility: float
    reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


@dataclass
class Claim:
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
        return "Outperform" if self.p_outperform >= 0.5 else "Underperform"

    @property
    def confidence_label(self) -> str:
        edge = abs(self.p_outperform - 0.5)
        if edge < 0.05:
            return "Low (close to a coin flip)"
        if edge < 0.10:
            return "Moderate"
        return "Higher (still uncertain)"

    def headline(self) -> str:
        pct = round(self.p_outperform * 100)
        return f"{pct}% probability that {self.name} beats the {self.benchmark} over the next {self.horizon_days} trading days"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["direction"] = self.direction
        d["confidence"] = self.confidence_label
        d["headline"] = self.headline()
        return d


@dataclass
class Position:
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
    name: str
    loss_pct: float  # negative number = loss
    within_limit: bool
    detail: str


@dataclass
class Portfolio:
    positions: list[Position]
    cash_inr: float
    capital_inr: float
    metrics: dict[str, float]
    stress_tests: list[StressResult]
    notes: list[str]

    @property
    def gross_exposure(self) -> float:
        return sum(p.weight for p in self.positions)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["gross_exposure"] = self.gross_exposure
        return d
