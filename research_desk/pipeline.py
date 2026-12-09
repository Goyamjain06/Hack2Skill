"""Orchestrator: the full research desk in one call.

snapshot + user feed
    -> Manipulation Guard (quarantine / hold out / accept)
    -> Research agent (evidence pack per stock, macro events)
    -> Bull / Bear / Skeptic debate (rule-based + optional Gemini)
    -> Citation Verifier (no source, no claim)
    -> Judge (calibrated probability)
    -> Risk Manager (paper portfolio + stress tests)
    -> Explainer + guardrails (plain English / Hindi)
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field

from research_desk.agents.citations import CitationReport, CitationVerifier
from research_desk.agents.debate import DebateStats, run_debate
from research_desk.agents.guard import ManipulationGuard
from research_desk.agents.judge import JudgeAgent
from research_desk.agents.llm import LLMClient
from research_desk.agents.researcher import EvidencePack, ResearchAgent, extract_macro_events
from research_desk.agents.risk import RiskManager
from research_desk.config import UNIVERSE, ForecastConfig, RiskLimits, company_aliases
from research_desk.data.loader import MarketSnapshot
from research_desk.data.store import DocumentStore, make_doc_id
from research_desk.forecasting import CalibrationReport, calibrate
from research_desk.models import Claim, DocKind, Document, Forecast, GuardVerdict, MacroEvent, Portfolio, utcnow

log = logging.getLogger(__name__)


@dataclass
class TickerAnalysis:
    """Everything the desk produced for one stock."""

    pack: EvidencePack
    debate: dict[str, list[Claim]]
    citation_report: CitationReport
    forecast: Forecast
    debate_stats: DebateStats = field(default_factory=DebateStats)


@dataclass
class DeskResult:
    """One full run of the desk: analyses, portfolio, guard verdicts and provenance."""

    analyses: dict[str, TickerAnalysis]
    portfolio: Portfolio
    verdicts: dict[str, GuardVerdict]
    macro_events: list[MacroEvent]
    calibration: CalibrationReport
    store: DocumentStore
    mode: str
    sources: list[str]
    engine: str
    llm_usage: dict[str, int]
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def forecasts(self) -> list[Forecast]:
        """Forecasts of every analysed stock."""
        return [a.forecast for a in self.analyses.values()]

    @property
    def citation_faithfulness(self) -> float:
        """Share of all agent claims that passed the citation check."""
        total = sum(a.citation_report.total for a in self.analyses.values())
        ok = sum(a.citation_report.verified for a in self.analyses.values())
        return ok / total if total else 1.0


def detect_ticker(text: str) -> str | None:
    """Map free text to a universe ticker by symbol, company name or common alias."""
    low = text.lower()
    best: tuple[int, str] | None = None
    for ticker in UNIVERSE:
        for alias in company_aliases(ticker):
            hit = re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", low)
            if hit and (best is None or len(alias) > best[0]):
                best = (len(alias), ticker)
    return best[1] if best else None


def make_user_document(
    title: str,
    text: str = "",
    source_name: str = "",
    url: str = "",
    kind: DocKind = DocKind.NEWS,
    ticker: str | None = "auto",
) -> Document:
    """A feed item added live (e.g. by a judge). Marked ``added_by_user``."""
    if ticker == "auto":
        ticker = detect_ticker(f"{title} {text}")
    now = utcnow()
    return Document(
        doc_id=make_doc_id(DocKind(kind), ticker, f"user:{now.isoformat()}:{title}:{text}").replace(
            kind.value.upper(), f"USER{kind.value.upper()}", 1
        ),
        kind=DocKind(kind),
        source_name=source_name.strip() or "Unknown",
        title=title.strip(),
        text=text.strip() or title.strip(),
        ticker=ticker,
        url=url.strip(),
        published=now,
        added_by_user=True,
    )


def calibration_document(report: CalibrationReport) -> Document:
    """The backtest result as a citable document, so agents can refer to it."""
    return Document(
        doc_id=make_doc_id(DocKind.MODEL, None, f"calibration:{report.summary()}"),
        kind=DocKind.MODEL,
        source_name="Desk backtest (computed from Yahoo Finance prices)",
        title="Quant signal calibration",
        text=report.summary(),
    )


class ResearchDesk:
    """Runs the whole pipeline: guard, research, debate, verification, judge, risk."""

    def __init__(self, llm: LLMClient | None = None, limits: RiskLimits | None = None, cfg: ForecastConfig | None = None) -> None:
        """Without an LLM client every agent uses its rule-based version."""
        self.llm = llm
        self.limits = limits or RiskLimits()
        self.cfg = cfg or ForecastConfig()
        self.guard = ManipulationGuard()
        self.researcher = ResearchAgent()
        self.verifier = CitationVerifier()
        self.judge = JudgeAgent(self.cfg, self.limits)
        self.risk = RiskManager(self.limits)

    def run(
        self,
        snapshot: MarketSnapshot,
        user_feed: list[Document] | None = None,
        deep_dive: set[str] | frozenset[str] = frozenset(),
        calibration: CalibrationReport | None = None,
    ) -> DeskResult:
        """Analyse every stock in the snapshot; Gemini debates only the ``deep_dive`` stocks."""
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        calibration = calibration or calibrate(snapshot.prices, self.cfg)
        timings["calibration_s"] = time.perf_counter() - t0

        store = DocumentStore()
        store.add_many(snapshot.documents)
        store.add(calibration_document(calibration))
        store.add_many(user_feed or [])

        t1 = time.perf_counter()
        verdicts = self.guard.review(store.documents)
        if self.llm is not None and self.llm.enabled and user_feed:
            self.guard.llm_second_opinion(user_feed, verdicts, self.llm)
        macro = extract_macro_events(store, verdicts)
        timings["guard_s"] = time.perf_counter() - t1

        t2 = time.perf_counter()
        staged = []
        for ticker in snapshot.tickers:
            pack = self.researcher.build(ticker, snapshot.features[ticker], store, verdicts, macro)
            use_llm = self.llm if (self.llm is not None and ticker in deep_dive) else None
            debate, stats = run_debate(pack, store, use_llm)
            claims = [c for agent_claims in debate.values() for c in agent_claims]
            verified, rejected, report = self.verifier.verify(claims, store, verdicts)
            staged.append((ticker, pack, debate, stats, verified, rejected, report))

        # Centre evidence adjustments across the universe (needs a few names to be meaningful).
        debate_center = macro_center = 0.0
        if len(staged) >= self.cfg.min_stocks_to_centre:
            raws = [self.judge.raw_adjustments(pack, verified) for _, pack, _, _, verified, *_ in staged]
            debate_center = sum(r[0] for r in raws) / len(raws)
            macro_center = sum(r[1] for r in raws) / len(raws)

        analyses: dict[str, TickerAnalysis] = {}
        for ticker, pack, debate, stats, verified, rejected, report in staged:
            forecast = self.judge.decide(pack, verified, rejected, calibration, stats.engine_label(), debate_center, macro_center)
            analyses[ticker] = TickerAnalysis(pack, debate, report, forecast, stats)
        timings["agents_s"] = time.perf_counter() - t2

        t3 = time.perf_counter()
        portfolio = self.risk.build([a.forecast for a in analyses.values()], snapshot.prices, snapshot.features)
        timings["risk_s"] = time.perf_counter() - t3
        timings["total_s"] = time.perf_counter() - t0

        return DeskResult(
            analyses=analyses,
            portfolio=portfolio,
            verdicts=verdicts,
            macro_events=macro,
            calibration=calibration,
            store=store,
            mode=snapshot.mode,
            sources=snapshot.sources,
            engine=self._engine_summary(analyses),
            llm_usage=dict(self.llm.usage) if self.llm is not None else {},
            timings=timings,
        )

    def _engine_summary(self, analyses: dict[str, TickerAnalysis]) -> str:
        """What really ran in this desk run (not just what is configured)."""
        tasks = sum(a.debate_stats.llm_tasks for a in analyses.values())
        ok = sum(a.debate_stats.llm_ok for a in analyses.values())
        if self.llm is None or not self.llm.enabled or tasks == 0:
            return "rule-based"
        if ok == 0:
            return "rule-based (Gemini unavailable)"
        return f"gemini:{getattr(self.llm, 'model', None) or 'unknown'} ({ok}/{tasks} debate tasks)"
