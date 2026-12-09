"""Debate agents: Bull, Bear and Skeptic argue from the same evidence pack.

Each claim must cite passage IDs. Rule-based agents always run (fast,
deterministic, free); when Gemini is configured the agents also run an
LLM debate with a rebuttal round. Every claim, from either engine, is then
checked by the Citation Verifier before the Judge sees it.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from research_desk.agents.llm import LLMClient, evidence_block
from research_desk.agents.researcher import EvidencePack
from research_desk.config import BENCHMARK_NAME, RATE_SENSITIVITY_PER_25BPS, UNIVERSE, EvidenceThresholds, symbol
from research_desk.data.market import pct
from research_desk.data.store import DocumentStore
from research_desk.models import Claim, DocKind, Status

log = logging.getLogger(__name__)


TH = EvidenceThresholds()


@dataclass(frozen=True)
class _Fact:
    """A number exactly as written in its passage, its numeric value, and where it came from."""

    text: str
    value: float
    passage_id: str


def _parse_number(text: str) -> float | None:
    """``"+29.95%"`` -> 29.95, ``"1,234.5"`` -> 1234.5; ``None`` if there is no leading number."""
    try:
        return float(text.replace("%", "").replace("+", "").replace(",", "").split()[0])
    except (ValueError, IndexError):
        return None


def _fundamental(pack: EvidencePack, label: str) -> _Fact | None:
    """Read ``"<SYM> <label> is <value>."`` from the fundamentals document."""
    passage = pack.find(pack.fundamental_passages, f" {label} is ")
    if passage is None:
        return None
    text = passage.text.split(f" {label} is ", 1)[1].split(". ")[0].rstrip(".")
    value = _parse_number(text)
    return None if value is None else _Fact(text, value, passage.passage_id)


def _side(bullish: bool) -> tuple[str, str]:
    """(agent name, stance) for one side of the debate."""
    return ("Bull", "bull") if bullish else ("Bear", "bear")


def _claim(text: str, stance: str, agent: str, passage_id: str, strength: float, category: str) -> Claim:
    return Claim(text, stance, agent, [passage_id], strength, category)


# ---------------------------------------------------------------------------
# Rule-based agents
# ---------------------------------------------------------------------------
def _quant_claims(pack: EvidencePack, bullish: bool) -> list[Claim]:
    """Relative-return and trend points for one side."""
    f, sym = pack.features, symbol(pack.ticker)
    agent, stance = _side(bullish)
    out: list[Claim] = []
    for months, key, idx_key, ret_key in ((3, "rel_3m", "idx_ret_3m", "ret_3m"), (6, "rel_6m", "idx_ret_6m", "ret_6m")):
        rel = f.get(key)
        passage = pack.find(pack.price_passages, f"{months}-month return")
        if rel is None or passage is None or (rel > 0) != bullish or abs(rel) < TH.min_relative_move:
            continue
        verb = "outperformed" if bullish else "lagged"
        text = f"{sym} {verb} the {BENCHMARK_NAME} over {months} months ({pct(f[ret_key])} vs {pct(f[idx_key])})."
        out.append(_claim(text, stance, agent, passage.passage_id, min(0.3 + abs(rel) * 3, 0.8), "quant"))
    dist = f.get("dist_200dma")
    passage = pack.find(pack.price_passages, "200-day average")
    if dist is not None and passage is not None and (dist > 0) == bullish and abs(dist) > TH.min_trend_distance:
        trend = "above" if bullish else "below"
        text = f"{sym} trades {pct(dist)} versus its 200-day average, i.e. {trend} its long-term trend line."
        out.append(_claim(text, stance, agent, passage.passage_id, 0.4, "quant"))
    return out


def _fundamental_claims(pack: EvidencePack, bullish: bool) -> list[Claim]:
    """Profitability, growth, valuation and leverage points for one side."""
    sym = symbol(pack.ticker)
    agent, stance = _side(bullish)
    roe = _fundamental(pack, "Return on equity")
    earnings = _fundamental(pack, "Earnings growth (YoY)")
    revenue = _fundamental(pack, "Revenue growth (YoY)")
    pe = _fundamental(pack, "Trailing P/E")
    debt = _fundamental(pack, "Debt/Equity")
    out: list[Claim] = []
    if bullish:
        if roe and roe.value >= TH.roe_strong_pct:
            text = f"{sym} return on equity is {roe.text}, a sign of efficient use of shareholder capital."
            out.append(_claim(text, stance, agent, roe.passage_id, 0.4, "fundamental"))
        if earnings and earnings.value >= TH.earnings_growth_strong_pct:
            out.append(_claim(f"{sym} earnings grew {earnings.text} year on year.", stance, agent, earnings.passage_id, 0.5, "fundamental"))
        if revenue and revenue.value >= TH.revenue_growth_strong_pct:
            text = f"{sym} revenue growth is {revenue.text} year on year."
            out.append(_claim(text, stance, agent, revenue.passage_id, 0.4, "fundamental"))
        return out
    if pe and pe.value >= TH.pe_rich:
        text = f"{sym} trailing P/E is {pe.text}, a rich valuation that leaves little room for disappointment."
        out.append(_claim(text, stance, agent, pe.passage_id, 0.4, "fundamental"))
    if earnings and earnings.value < 0:
        text = f"{sym} earnings growth is {earnings.text} year on year, i.e. profits are shrinking."
        out.append(_claim(text, stance, agent, earnings.passage_id, 0.5, "fundamental"))
    if debt and debt.value >= TH.debt_equity_high and pack.sector != "Financials":
        text = f"{sym} debt/equity is {debt.text}, a heavily leveraged balance sheet."
        out.append(_claim(text, stance, agent, debt.passage_id, 0.4, "fundamental"))
    return out


def _news_claims(pack: EvidencePack, bullish: bool) -> list[Claim]:
    """Up to three clearly positive (bull) or negative (bear) vetted headlines or filings."""
    agent, stance = _side(bullish)
    out: list[Claim] = []
    for item in pack.news:
        tone_ok = item.sentiment >= TH.news_sentiment if bullish else item.sentiment <= -TH.news_sentiment
        if not tone_ok:
            continue
        tone = "Positive" if bullish else "Negative"
        is_filing = item.doc.kind is DocKind.FILING
        quoted = item.passage.text if is_filing else item.doc.title
        text = f'{tone} {"filing" if is_filing else "report"} from {item.doc.source_name}: "{quoted[:220]}"'
        strength = round(0.3 + 0.4 * abs(item.sentiment) * item.credibility, 2)
        out.append(_claim(text, stance, agent, item.passage.passage_id, strength, "filing" if is_filing else "news"))
    return out[:3]


#: Average rate sensitivity of the universe: macro effects are argued relative to it.
_MEAN_SENSITIVITY = sum(RATE_SENSITIVITY_PER_25BPS.get(m["sector"], 0.0) for m in UNIVERSE.values()) / len(UNIVERSE)


def _macro_claims(pack: EvidencePack) -> list[Claim]:
    """Verified RBI moves, argued relative to the market because the target is relative."""
    out: list[Claim] = []
    for ev in pack.macro:
        if ev.status is not Status.ACCEPTED:
            continue
        sens = RATE_SENSITIVITY_PER_25BPS.get(pack.sector, RATE_SENSITIVITY_PER_25BPS["Other"]) - _MEAN_SENSITIVITY
        effect = sens * (ev.bps / 25) * (1 if ev.kind == "rate_hike" else -1) * ev.weight
        if abs(effect) < 1e-3:
            continue
        stance = "bull" if effect > 0 else "bear"
        tone = "relatively supportive" if effect > 0 else "a relative headwind"
        text = (
            f"Verified RBI policy move is {tone} for {pack.sector} stocks like {symbol(pack.ticker)} "
            f'versus the wider market: "{ev.summary[:160]}"'
        )
        out.append(_claim(text, stance, "Bull" if stance == "bull" else "Bear", ev.passage_id, 0.5, "macro"))
    return out


def rule_based_bull(pack: EvidencePack) -> list[Claim]:
    """Every rule-based reason the stock could beat the index."""
    macro = [c for c in _macro_claims(pack) if c.stance == "bull"]
    return _quant_claims(pack, True) + _fundamental_claims(pack, True) + _news_claims(pack, True) + macro


def rule_based_bear(pack: EvidencePack) -> list[Claim]:
    """Every rule-based reason the stock could lag the index."""
    claims = _quant_claims(pack, False) + _fundamental_claims(pack, False) + _news_claims(pack, False)
    vol = pack.features.get("vol_1y")
    passage = pack.find(pack.price_passages, "annualised volatility")
    if vol is not None and passage is not None and vol > TH.high_volatility:
        text = (
            f"{symbol(pack.ticker)} annualised volatility is {pct(vol, signed=False)}, so short-term swings can easily overwhelm any edge."
        )
        claims.append(_claim(text, "bear", "Bear", passage.passage_id, 0.3, "quant"))
    return claims + [c for c in _macro_claims(pack) if c.stance == "bear"]


def _context_claims(pack: EvidencePack) -> list[Claim]:
    """Official NSE records: cited as context, never as a forecast signal."""
    out: list[Claim] = []
    check = pack.find(pack.official_passages, "price cross-check")
    if check is not None:
        out.append(_claim(f"Data check: {check.text}", "neutral", "Skeptic", check.passage_id, 0.1, "model"))
    for passage in pack.official_passages:
        if "corporate action" in passage.text:
            text = f"Official NSE record, context only (already reflected in the price, not a forecast signal): {passage.text}"
            out.append(_claim(text, "neutral", "Skeptic", passage.passage_id, 0.1, "model"))
    return out


def rule_based_skeptic(pack: EvidencePack) -> list[Claim]:
    """Challenges to both sides: what is priced in, amplified risk, and how weak the signal is."""
    f, sym = pack.features, symbol(pack.ticker)
    out = _context_claims(pack)
    rsi = f.get("rsi_14")
    passage = pack.find(pack.price_passages, "RSI")
    if rsi is not None and passage is not None:
        if rsi >= TH.rsi_overbought:
            text = f"{sym} 14-day RSI is {rsi:.1f}: overbought, so part of the good news may already be priced in."
            out.append(_claim(text, "bear", "Skeptic", passage.passage_id, 0.3, "quant"))
        elif rsi <= TH.rsi_oversold:
            text = f"{sym} 14-day RSI is {rsi:.1f}: oversold, so the selling may be overdone and a bounce is possible."
            out.append(_claim(text, "bull", "Skeptic", passage.passage_id, 0.3, "quant"))
    beta = f.get("beta_1y")
    passage = pack.find(pack.price_passages, "beta")
    if beta is not None and passage is not None and beta > TH.high_beta:
        text = (
            f"{sym} beta to the {BENCHMARK_NAME} over 1 year is {beta:.2f}: it amplifies market moves, "
            "so a market-wide fall would hit it harder."
        )
        out.append(_claim(text, "neutral", "Skeptic", passage.passage_id, 0.2, "quant"))
    passage = pack.find(pack.model_passages, "Brier")
    if passage is not None:
        text = (
            "Historical 4-week calls from this signal are noisy (see the desk's out-of-sample Brier score "
            "versus a coin flip), so the forecast stays modest."
        )
        out.append(_claim(text, "neutral", "Skeptic", passage.passage_id, 0.2, "model"))
    rel1 = f.get("rel_1m")
    passage = pack.find(pack.price_passages, "1-month return")
    if rel1 is not None and passage is not None and abs(rel1) > TH.big_one_month_move:
        text = (
            f"{sym} 1-month return was {pct(f['ret_1m'])} versus {pct(f['idx_ret_1m'])} for the {BENCHMARK_NAME}; "
            "a short-term move this large often partly reverses."
        )
        out.append(_claim(text, "bear" if rel1 > 0 else "bull", "Skeptic", passage.passage_id, 0.25, "quant"))
    return out


# ---------------------------------------------------------------------------
# LLM debate
# ---------------------------------------------------------------------------
ROLE_BRIEFS = {
    "Bull": "You are the BULL analyst. Argue why this stock could BEAT the NIFTY 50 over the next 4 weeks.",
    "Bear": "You are the BEAR analyst. Argue why this stock could LAG the NIFTY 50 over the next 4 weeks.",
    "Skeptic": (
        "You are the SKEPTIC. Challenge BOTH the bull and bear arguments: data gaps, what is already priced in, "
        "weak evidence, and uncertainty. Point out claims that overreach."
    ),
}

CLAIM_FORMAT = (
    'Return JSON: {"claims": [{"text": str, "stance": "bull"|"bear"|"neutral", "citations": [passage_id, ...], '
    '"strength": number between 0 and 1}]}. At most 4 claims, each one sentence in plain English. Every claim '
    "MUST cite at least one passage id exactly as written in square brackets in the evidence. Copy numbers exactly "
    "as they appear in the cited passage. Do not invent numbers, events or sources."
)


@dataclass
class DebateStats:
    """What actually produced the debate for one stock.

    A Gemini *task* is one structured request: bull, bear, skeptic, and up to
    two rebuttals. A task that fails (error, timeout, unusable answer) falls
    back to the rule-based claims, which are always present.
    """

    llm_tasks: int = 0
    llm_ok: int = 0
    failed_roles: list[str] = field(default_factory=list)

    def record(self, role: str, claims: list[Claim] | None) -> list[Claim]:
        """Count one debate task; ``None`` means Gemini failed and the rule-based claims were used."""
        self.llm_tasks += 1
        if claims is None:
            self.failed_roles.append(role)
            return []
        self.llm_ok += 1
        return claims

    def engine_label(self) -> str:
        """e.g. "gemini 3/5, rules 2/5", or "rule-based" when Gemini was not asked."""
        if self.llm_tasks == 0:
            return "rule-based"
        fallback = self.llm_tasks - self.llm_ok
        return f"gemini {self.llm_ok}/{self.llm_tasks}, rules {fallback}/{self.llm_tasks}"


def _llm_claims(
    llm: LLMClient, role: str, pack: EvidencePack, store: DocumentStore, opponents: list[Claim] | None = None
) -> list[Claim] | None:
    """One Gemini task. Returns ``None`` if Gemini gave no usable answer (caller falls back to rules)."""
    evidence = evidence_block(pack.evidence_triples(store))
    prompt = f"Company: {pack.name} ({pack.ticker}), sector {pack.sector}. Benchmark: {BENCHMARK_NAME}.\n{evidence}\n"
    if opponents:
        prompt += "\nArguments from the other side (rebut the weakest, citing evidence):\n" + "\n".join(
            f"- {c.text} {c.citations}" for c in opponents[:6]
        )
    data = llm.generate_json(f"{ROLE_BRIEFS[role]}\n{CLAIM_FORMAT}", prompt)
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        return None
    out: list[Claim] = []
    default_stance = {"Bull": "bull", "Bear": "bear", "Skeptic": "neutral"}[role]
    for item in data["claims"][:4]:
        if not isinstance(item, dict) or not item.get("text"):
            continue
        cites = [str(c).strip("[] ") for c in (item.get("citations") or []) if c]
        raw_stance = str(item.get("stance", ""))
        stance = raw_stance if role == "Skeptic" and raw_stance in ("bull", "bear", "neutral") else default_stance
        try:
            strength = float(item.get("strength", 0.5))
        except (TypeError, ValueError):
            strength = 0.5
        out.append(Claim(str(item["text"])[:400], stance, f"{role} (Gemini)", cites, max(0.0, min(strength, 1.0)), "llm"))
    return out


def run_debate(pack: EvidencePack, store: DocumentStore, llm: LLMClient | None = None) -> tuple[dict[str, list[Claim]], DebateStats]:
    """Claims grouped by agent, plus a record of which Gemini tasks succeeded.

    Rule-based claims are always included. With Gemini: bull and bear run in
    parallel, then the skeptic and two rebuttals run against their answers.
    """
    debate = {
        "Bull": rule_based_bull(pack),
        "Bear": rule_based_bear(pack),
        "Skeptic": rule_based_skeptic(pack),
    }
    stats = DebateStats()
    if llm is None or not llm.enabled:
        return debate, stats
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_bull = pool.submit(_llm_claims, llm, "Bull", pack, store)
            f_bear = pool.submit(_llm_claims, llm, "Bear", pack, store)
            bull = stats.record("Bull", f_bull.result())
            bear = stats.record("Bear", f_bear.result())
            f_skep = pool.submit(_llm_claims, llm, "Skeptic", pack, store, bull + bear)
            f_rb_bull = pool.submit(_llm_claims, llm, "Bull", pack, store, bear) if bear else None
            f_rb_bear = pool.submit(_llm_claims, llm, "Bear", pack, store, bull) if bull else None
            skeptic = stats.record("Skeptic", f_skep.result())
            rebut_bull = stats.record("Bull rebuttal", f_rb_bull.result())[:2] if f_rb_bull else []
            rebut_bear = stats.record("Bear rebuttal", f_rb_bear.result())[:2] if f_rb_bear else []
        for c in rebut_bull + rebut_bear:
            c.agent += " rebuttal"
        debate["Bull"] += bull + rebut_bull
        debate["Bear"] += bear + rebut_bear
        debate["Skeptic"] += skeptic
    except Exception as exc:  # never let the LLM take the desk down
        log.warning("LLM debate failed, using rule-based claims only: %s", exc)
    return debate, stats
