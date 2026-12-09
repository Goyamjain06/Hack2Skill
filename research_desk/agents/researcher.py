"""Research agent: turns the vetted document store into an evidence pack.

Only ACCEPTED documents become evidence. UNVERIFIED and QUARANTINED items are
listed separately so the desk can show what it ignored and why.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from research_desk.config import company_name, sector_of
from research_desk.data.store import DocumentStore
from research_desk.models import DocKind, Document, GuardVerdict, MacroEvent, Passage, Status

POSITIVE = (
    "beat",
    "beats",
    "growth",
    "grows",
    "record",
    "surge",
    "surges",
    "jump",
    "jumps",
    "rise",
    "rises",
    "gain",
    "gains",
    "upgrade",
    "upgrades",
    "strong",
    "approves",
    "dividend",
    "wins",
    "order win",
    "expansion",
    "raises guidance",
    "outperform",
    "rally",
    "rallies",
    "buyback",
    "bonus",
    "robust",
    "improved",
    "improves",
    "profit up",
    "higher",
    "boost",
    "boosts",
    "soar",
    "soars",
    "top pick",
)
NEGATIVE = (
    "miss",
    "misses",
    "fall",
    "falls",
    "decline",
    "declines",
    "drop",
    "drops",
    "slump",
    "downgrade",
    "downgrades",
    "weak",
    "loss",
    "losses",
    "cuts guidance",
    "pressure",
    "probe",
    "penalty",
    "fine",
    "lawsuit",
    "plunge",
    "plunges",
    "slide",
    "slides",
    "lower",
    "concern",
    "concerns",
    "slowdown",
    "headwind",
    "headwinds",
    "resign",
    "default",
    "fraud",
    "sell-off",
    "selloff",
    "tumble",
    "tumbles",
    "sink",
    "sinks",
    "warning",
    "underperform",
    "disappoint",
    "disappoints",
)

_HIKE = re.compile(
    r"\b(hike[sd]?|rais(e|es|ed|ing)|increas(e|es|ed|ing))\b.{0,50}\b(repo|policy|interest|benchmark|key)\s+rates?"
    r"|\b(repo|policy|interest|benchmark|key)\s+rates?\b.{0,40}\b(hike|raise|increase|up\s+by)",
    re.I,
)
_CUT = re.compile(
    r"\b(cut[s]?|reduc(e|es|ed|ing)|lower(s|ed|ing)?|slash(es|ed)?)\b.{0,50}\b(repo|policy|interest|benchmark|key)\s+rates?"
    r"|\b(repo|policy|interest|benchmark|key)\s+rates?\b.{0,40}\b(cut|reduc|lower)",
    re.I,
)
_HOLD = re.compile(r"\b(keeps?|kept|holds?|held|unchanged|status quo|pause[sd]?)\b", re.I)
_BPS = re.compile(r"(\d{1,3})\s*(?:bps|bp|basis\s+points?)", re.I)
_PCT_POINTS = re.compile(r"\bby\s+(0?\.\d+|\d(?:\.\d+)?)\s*(?:%|percent|percentage\s+points?)", re.I)
_INDIA_POLICY = re.compile(r"\b(rbi|reserve bank|repo|mpc|monetary policy committee|india)\b", re.I)


def headline_sentiment(text: str) -> float:
    low = f" {text.lower()} "
    pos = sum(1 for w in POSITIVE if f" {w}" in low)
    neg = sum(1 for w in NEGATIVE if f" {w}" in low)
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


def extract_macro_events(store: DocumentStore, verdicts: dict[str, GuardVerdict]) -> list[MacroEvent]:
    events: list[MacroEvent] = []
    for doc in store.documents:
        if doc.kind in (DocKind.PRICE, DocKind.FUNDAMENTAL, DocKind.MODEL):
            continue
        verdict = verdicts.get(doc.doc_id)
        if verdict is None or verdict.status is Status.QUARANTINED:
            continue
        for passage in store.passages_of(doc.doc_id):
            text = passage.text
            if not _INDIA_POLICY.search(doc.full_text):
                continue
            hike, cut = _HIKE.search(text), _CUT.search(text)
            if not (hike or cut) or (_HOLD.search(text) and not _BPS.search(text)):
                continue
            kind = "rate_hike" if hike and not cut else "rate_cut" if cut and not hike else None
            if kind is None:
                continue
            m = _BPS.search(text)
            if m:
                bps = int(m.group(1))
            else:
                pm = _PCT_POINTS.search(text)
                bps = int(round(float(pm.group(1)) * 100)) if pm else 25
            bps = max(5, min(bps, 200))
            events.append(MacroEvent(kind, bps, doc.doc_id, passage.passage_id, verdict.status, text[:200]))
            break
    return events


@dataclass
class NewsItem:
    passage: Passage
    doc: Document
    sentiment: float
    credibility: float


@dataclass
class EvidencePack:
    ticker: str
    name: str
    sector: str
    features: dict
    price_passages: list[Passage] = field(default_factory=list)
    fundamental_passages: list[Passage] = field(default_factory=list)
    news: list[NewsItem] = field(default_factory=list)
    model_passages: list[Passage] = field(default_factory=list)
    macro: list[MacroEvent] = field(default_factory=list)
    held_out: list[tuple[Document, GuardVerdict]] = field(default_factory=list)

    def find(self, passages: list[Passage], *needles: str) -> Passage | None:
        for p in passages:
            low = p.text.lower()
            if all(n.lower() in low for n in needles):
                return p
        return None

    def evidence_triples(self, store: DocumentStore, limit: int = 30) -> list[tuple[str, str, str]]:
        out: list[tuple[str, str, str]] = []
        for p in self.price_passages + self.fundamental_passages + self.model_passages:
            out.append((p.passage_id, store.get_doc(p.doc_id).source_name, p.text))  # type: ignore[union-attr]
        for item in self.news:
            out.append((item.passage.passage_id, item.doc.source_name, item.passage.text))
        for ev in self.macro:
            if ev.status is Status.ACCEPTED:
                p = store.get_passage(ev.passage_id)
                if p:
                    out.append((p.passage_id, store.get_doc(p.doc_id).source_name, p.text))  # type: ignore[union-attr]
        return out[:limit]


class ResearchAgent:
    name = "Researcher"

    def build(
        self,
        ticker: str,
        features: dict,
        store: DocumentStore,
        verdicts: dict[str, GuardVerdict],
        macro_events: list[MacroEvent],
        max_news: int = 8,
    ) -> EvidencePack:
        pack = EvidencePack(ticker, company_name(ticker), sector_of(ticker), features, macro=list(macro_events))
        news_items: list[NewsItem] = []
        for doc in store.docs_for(ticker, include_market=True):
            verdict = verdicts.get(doc.doc_id)
            if verdict is None:
                continue
            if verdict.status is not Status.ACCEPTED:
                if doc.ticker == ticker or doc.ticker is None and doc.added_by_user:
                    pack.held_out.append((doc, verdict))
                continue
            passages = store.passages_of(doc.doc_id)
            if doc.kind is DocKind.PRICE and doc.ticker == ticker:
                pack.price_passages.extend(passages)
            elif doc.kind is DocKind.FUNDAMENTAL and doc.ticker == ticker:
                pack.fundamental_passages.extend(passages)
            elif doc.kind is DocKind.MODEL:
                pack.model_passages.extend(passages)
            elif doc.kind in (DocKind.NEWS, DocKind.FILING, DocKind.SOCIAL) and doc.ticker == ticker and passages:
                news_items.append(NewsItem(passages[0], doc, headline_sentiment(doc.full_text), verdict.credibility))
        news_items.sort(key=lambda n: (n.doc.added_by_user, n.doc.published.timestamp() if n.doc.published else 0.0), reverse=True)
        pack.news = news_items[:max_news]
        return pack
