"""Research agent: turns the vetted document store into an evidence pack.

Only ACCEPTED documents become evidence. UNVERIFIED and QUARANTINED items are
listed separately so the desk can show what it ignored and why.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from research_desk.config import MACRO_HALF_LIFE_DAYS, NEWS_MAX_AGE_DAYS, company_name, mentions_company, sector_of
from research_desk.data.nse_mcp import SOURCE as NSE_MCP_SOURCE
from research_desk.data.store import DocumentStore
from research_desk.models import DocKind, Document, GuardVerdict, MacroEvent, Passage, Status, utcnow

POSITIVE = (
    "beat",
    "beats",
    "beat estimates",
    "growth",
    "grows",
    "grew",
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
    "upgraded",
    "strong",
    "approves",
    "approval",
    "dividend",
    "wins",
    "bags",
    "order win",
    "wins order",
    "bags order",
    "new order",
    "orders worth",
    "contract",
    "deal",
    "deals",
    "partnership",
    "expansion",
    "raises guidance",
    "outperform",
    "buyback",
    "bonus",
    "robust",
    "improved",
    "improves",
    "profit up",
    "boost",
    "boosts",
    "soar",
    "soars",
    "top pick",
    "launch",
    "launches",
    "selected",
    "milestone",
)
NEGATIVE = (
    "miss",
    "misses",
    "missed",
    "fall",
    "falls",
    "fell",
    "decline",
    "declines",
    "drop",
    "drops",
    "slump",
    "downgrade",
    "downgrades",
    "downgraded",
    "weak",
    "weaker",
    "loss",
    "losses",
    "cuts guidance",
    "pressure",
    "probe",
    "penalty",
    "fined",
    "lawsuit",
    "plunge",
    "plunges",
    "slide",
    "slides",
    "slip",
    "slips",
    "lower",
    "concern",
    "concerns",
    "slowdown",
    "headwind",
    "headwinds",
    "resign",
    "resigns",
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
    "challenge",
    "challenges",
    "faces",
    "pause",
    "worries",
    "fears",
    "recall",
    "recalls",
    "regulatory action",
    "warning letter",
    "strike",
    "outage",
)
_WORDS = re.compile(r"[a-z]+(?:-[a-z]+)?")

#: Headlines that only restate the price move (already in the quant data) or are
#: quote-page boilerplate. Counting them as "news" would double-count momentum.
PRICE_ACTION = re.compile(
    r"\b(share|shares|stock|stocks|scrip|share price)\b[^.]{0,60}?\b(gain\w*|ris(e|es|ing)|rose|jump\w*|surg\w*|"
    r"fall\w*|fell|slid\w*|slip\w*|drop\w*|declin\w*|tumbl\w*|rall\w*|edg\w* (higher|lower)|"
    r"hits? (a )?\d+-?(day|week|month|year) (high|low))\b",
    re.I,
)
BOILERPLATE = re.compile(
    r"(stock price, news, quote|outlook for the week|share price (today|live)|stocks? to (buy|watch)|"
    r"top (gainers|losers)|technical (view|outlook|analysis)|key financial ratios|price prediction)",
    re.I,
)


def headline_sentiment(text: str) -> float:
    """Lexicon score in [-1, 1]; price-action and boilerplate headlines score 0."""
    words = _WORDS.findall(text.lower())
    grams = set(words) | {f"{a} {b}" for a, b in zip(words, words[1:], strict=False)}
    pos = sum(1 for w in POSITIVE if w in grams)
    neg = sum(1 for w in NEGATIVE if w in grams)
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


def news_type(doc: Document) -> str:
    """'boilerplate', 'price_action' or 'substantive'."""
    if BOILERPLATE.search(doc.title):
        return "boilerplate"
    if doc.kind is DocKind.NEWS and PRICE_ACTION.search(doc.title):
        return "price_action"
    return "substantive"


_RATE = r"(?:repo|policy|interest|benchmark|key)(?:\s+(?:repo|policy|lending|interest))?\s+rates?"
#: A commercial bank changing its own product rates ("SBI hikes lending rates") is not a policy move.
_BANK_PRODUCT_RATE = re.compile(r"(?<!key )\b(?:deposit|fd|fixed\s+deposit|lending|loan|mclr|eblr|savings|home\s+loan)\s+rates?\b", re.I)
#: The central bank named as the one acting, e.g. "RBI ...", "Reserve Bank of India ...", "MPC ...".
_CB_SUBJECT = r"\b(?:rbi|reserve\s+bank(?:\s+of\s+india)?|mpc|monetary\s+policy\s+committee|central\s+bank)\b"
_UP = r"(?:hike[sd]?|rais(?:e|es|ed|ing)|increas(?:e|es|ed|ing))"
_DOWN = r"(?:cuts?|reduc(?:e|es|ed|ing)|lower(?:s|ed|ing)?|slash(?:es|ed)?|trim(?:s|med)?)"
_HIKE = re.compile(
    rf"\b{_UP}\b.{{0,50}}\b{_RATE}"
    rf"|\b{_RATE}\b.{{0,40}}\b(?:hike|raise|increase|up\s+by)"
    rf"|{_CB_SUBJECT}.{{0,60}}\b{_UP}\b.{{0,30}}\b(?:rates?|bps|basis)\b"  # "RBI hikes rates by 50 bps"
    rf"|{_CB_SUBJECT}.{{0,80}}\brate\s+(?:hike|increase)\b",  # "RBI delivers surprise 50 bps rate hike"
    re.I,
)
_CUT = re.compile(
    rf"\b{_DOWN}\b.{{0,50}}\b{_RATE}"
    rf"|\b{_RATE}\b.{{0,40}}\b(?:cut|reduc|lower)"
    rf"|{_CB_SUBJECT}.{{0,60}}\b{_DOWN}\b.{{0,30}}\b(?:rates?|bps|basis)\b"
    rf"|{_CB_SUBJECT}.{{0,80}}\brate\s+(?:cut|reduction)\b",
    re.I,
)
_HOLD = re.compile(r"\b(keeps?|kept|holds?|held|unchanged|status quo|pause[sd]?)\b", re.I)
#: A move that has not happened: "RBI may hike", "RBI likely to cut", "RBI to raise rates tomorrow".
_PROSPECTIVE = re.compile(
    rf"{_CB_SUBJECT}.{{0,40}}\b(?:may|might|could|likely|unlikely|expected|seen|set|poised|tipped|will|would|should|to)\s+"
    rf"(?:not\s+)?(?:to\s+)?(?:{_UP}|{_DOWN}|hold|keep|pause)\b",
    re.I,
)
_BPS = re.compile(r"(\d{1,3})\s*(?:bps|bp|basis\s+points?)", re.I)
_PCT_POINTS = re.compile(r"\bby\s+(0?\.\d+|\d(?:\.\d+)?)\s*(?:%|percent|percentage\s+points?)", re.I)
_FROM_TO = re.compile(
    r"\bfrom\s+(\d+(?:\.\d+)?)\s*%?\s+to\s+(\d+(?:\.\d+)?)\s*%|\bto\s+(\d+(?:\.\d+)?)\s*%\s+from\s+(\d+(?:\.\d+)?)\s*%", re.I
)
#: Sizes written in words, in basis points.
_WORD_SIZES = (
    (re.compile(r"\bthree[- ]quarters?\b.{0,25}\bpoints?\b", re.I), 75),
    (re.compile(r"\bhalf\b.{0,25}\bpoints?\b|\bhalf[- ]point\b", re.I), 50),
    (re.compile(r"\bquarter\b.{0,25}\bpoints?\b|\bquarter[- ]point\b", re.I), 25),
    (re.compile(r"\b(?:one|a\s+full|a)\s+percentage\s+point\b", re.I), 100),
)
_CENTRAL_BANK = re.compile(r"\b(rbi|reserve bank|central bank|repo|mpc|monetary policy|policy rate)\b", re.I)
_INDIA = re.compile(r"\b(rbi|reserve bank of india|india|indian)\b", re.I)


def rate_move_bps(text: str) -> int:
    """Size of a policy-rate move in basis points: "50 bps", "0.5 percentage point", "half a point", "from 6.5% to 7%"."""
    m = _BPS.search(text)
    if m:
        return int(m.group(1))
    pm = _PCT_POINTS.search(text)
    if pm:
        return int(round(float(pm.group(1)) * 100))
    for pattern, bps in _WORD_SIZES:
        if pattern.search(text):
            return bps
    ft = _FROM_TO.search(text)
    if ft:
        first, second = (ft.group(1), ft.group(2)) if ft.group(1) else (ft.group(3), ft.group(4))
        return int(round(abs(float(first) - float(second)) * 100))
    return 25


def _age_days(doc: Document) -> float:
    if doc.added_by_user or doc.published is None:
        return 0.0
    try:
        return max((utcnow() - doc.published).total_seconds() / 86400, 0.0)
    except TypeError:  # naive datetime from a provider
        return 0.0


def extract_macro_events(store: DocumentStore, verdicts: dict[str, GuardVerdict]) -> list[MacroEvent]:
    """Indian policy-rate moves (RBI), de-duplicated, with a recency weight.

    The passage itself must talk about the central bank / policy rate (so a bank
    raising *deposit* rates is not mistaken for an RBI hike), and the document
    must be about India (so a US Fed move is ignored). Expectations ("RBI may
    cut", "RBI likely to hike") are not events. Older events get less
    weight because markets price news in quickly (half-life 7 days).
    """
    found: dict[tuple[str, int], MacroEvent] = {}
    for doc in store.documents:
        if doc.kind in (DocKind.PRICE, DocKind.FUNDAMENTAL, DocKind.MODEL) or not _INDIA.search(doc.full_text):
            continue
        verdict = verdicts.get(doc.doc_id)
        if verdict is None or verdict.status is Status.QUARANTINED:
            continue
        for passage in store.passages_of(doc.doc_id):
            text = passage.text
            if not _CENTRAL_BANK.search(text):
                continue
            hike, cut = _HIKE.search(text), _CUT.search(text)
            if not (hike or cut) or (_HOLD.search(text) and not _BPS.search(text)):
                continue  # no move, or a hold
            if _PROSPECTIVE.search(text) or _BANK_PRODUCT_RATE.search(text):
                continue  # only an expectation ("RBI may cut ..."), or a bank's own lending/deposit rates
            kind = "rate_hike" if hike and not cut else "rate_cut" if cut and not hike else None
            if kind is None:
                continue
            bps = max(5, min(rate_move_bps(text), 200))
            age = _age_days(doc)
            event = MacroEvent(
                kind, bps, doc.doc_id, passage.passage_id, verdict.status, text[:200], 0.5 ** (age / MACRO_HALF_LIFE_DAYS), age
            )
            key = (kind, bps)
            current = found.get(key)
            rank = (event.status is Status.ACCEPTED, verdict.credibility, event.weight)
            if current is None or rank > (current.status is Status.ACCEPTED, verdicts[current.doc_id].credibility, current.weight):
                found[key] = event
            break
    return list(found.values())


@dataclass
class NewsItem:
    """A vetted headline or filing passage with its sentiment and source credibility."""

    passage: Passage
    doc: Document
    sentiment: float
    credibility: float


@dataclass
class EvidencePack:
    """Everything one stock's analysts may cite, already filtered by the Manipulation Guard."""

    ticker: str
    name: str
    sector: str
    features: dict
    price_passages: list[Passage] = field(default_factory=list)
    fundamental_passages: list[Passage] = field(default_factory=list)
    news: list[NewsItem] = field(default_factory=list)
    model_passages: list[Passage] = field(default_factory=list)
    official_passages: list[Passage] = field(default_factory=list)
    macro: list[MacroEvent] = field(default_factory=list)
    held_out: list[tuple[Document, GuardVerdict]] = field(default_factory=list)
    price_news: int = 0  # price-move headlines skipped (already in the price data)

    def find(self, passages: list[Passage], *needles: str) -> Passage | None:
        """First passage containing any of ``needles`` (case-insensitive), or ``None``."""
        for p in passages:
            low = p.text.lower()
            if all(n.lower() in low for n in needles):
                return p
        return None

    def evidence_triples(self, store: DocumentStore, limit: int = 30) -> list[tuple[str, str, str]]:
        """``(passage_id, source, text)`` rows for the LLM evidence block."""

        def source_of(passage: Passage) -> str:
            doc = store.get_doc(passage.doc_id)
            return doc.source_name if doc else "unknown source"

        context = self.price_passages + self.official_passages + self.fundamental_passages + self.model_passages
        out = [(p.passage_id, source_of(p), p.text) for p in context]
        out += [(item.passage.passage_id, item.doc.source_name, item.passage.text) for item in self.news]
        for ev in self.macro:
            macro_passage = store.get_passage(ev.passage_id) if ev.status is Status.ACCEPTED else None
            if macro_passage:
                out.append((macro_passage.passage_id, source_of(macro_passage), macro_passage.text))
        return out[:limit]


class ResearchAgent:
    """Builds an evidence pack per stock from accepted documents only."""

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
        """Collect the citable price, fundamental, news, filing, macro and model passages for one stock."""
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
            elif doc.ticker == ticker and (doc.kind is DocKind.OFFICIAL or doc.source_name == NSE_MCP_SOURCE):
                # Official exchange records (price cross-check, corporate actions): shown and cited as
                # context. A dividend that already went ex is not a forecast signal, so no sentiment.
                pack.official_passages.extend(passages)
            elif doc.kind in (DocKind.NEWS, DocKind.FILING, DocKind.SOCIAL) and doc.ticker == ticker and passages:
                kind = news_type(doc)
                too_old = doc.kind is DocKind.NEWS and _age_days(doc) > NEWS_MAX_AGE_DAYS
                off_topic = doc.kind is DocKind.NEWS and not doc.added_by_user and not mentions_company(doc.title, ticker)
                if kind == "boilerplate" or too_old or off_topic:
                    continue
                if kind == "price_action":
                    pack.price_news += 1
                    continue
                news_items.append(NewsItem(passages[0], doc, headline_sentiment(doc.full_text), verdict.credibility))
        news_items.sort(key=lambda n: (n.doc.added_by_user, n.doc.published.timestamp() if n.doc.published else 0.0), reverse=True)
        pack.news = news_items[:max_news]
        return pack
