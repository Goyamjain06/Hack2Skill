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
from research_desk.config import BENCHMARK_NAME, RATE_SENSITIVITY_PER_25BPS, UNIVERSE
from research_desk.data.market import pct
from research_desk.data.store import DocumentStore
from research_desk.models import Claim, DocKind, Status

log = logging.getLogger(__name__)


def _sym(pack: EvidencePack) -> str:
    return pack.ticker.replace(".NS", "")


def _fund_value(pack: EvidencePack, label: str) -> tuple[str | None, str | None]:
    """Return (formatted value as written in the passage, passage_id)."""
    p = pack.find(pack.fundamental_passages, f" {label} is ")
    if not p:
        return None, None
    value = p.text.split(f" {label} is ", 1)[1].split(". ")[0].rstrip(".")
    return value, p.passage_id


def _num(text: str | None) -> float | None:
    if not text:
        return None
    try:
        return float(text.replace("%", "").replace("+", "").replace(",", "").split()[0])
    except (ValueError, IndexError):
        return None


# ---------------------------------------------------------------------------
# Rule-based agents
# ---------------------------------------------------------------------------
def _quant_claims(pack: EvidencePack, bullish: bool) -> list[Claim]:
    f, sym, out = pack.features, _sym(pack), []
    agent = "Bull" if bullish else "Bear"
    stance = "bull" if bullish else "bear"
    for months, key, idx_key, ret_key in ((3, "rel_3m", "idx_ret_3m", "ret_3m"), (6, "rel_6m", "idx_ret_6m", "ret_6m")):
        rel = f.get(key)
        p = pack.find(pack.price_passages, f"{months}-month return")
        if rel is None or p is None or (rel > 0) != bullish or abs(rel) < 0.01:
            continue
        verb = "outperformed" if bullish else "lagged"
        out.append(
            Claim(
                f"{sym} {verb} the {BENCHMARK_NAME} over {months} months ({pct(f[ret_key])} vs {pct(f[idx_key])}).",
                stance,
                agent,
                [p.passage_id],
                min(0.3 + abs(rel) * 3, 0.8),
                "quant",
            )
        )
    dist = f.get("dist_200dma")
    p = pack.find(pack.price_passages, "200-day average")
    if dist is not None and p is not None and (dist > 0) == bullish and abs(dist) > 0.01:
        trend = "above" if bullish else "below"
        out.append(
            Claim(
                f"{sym} trades {pct(dist)} versus its 200-day average, i.e. {trend} its long-term trend line.",
                stance,
                agent,
                [p.passage_id],
                0.4,
                "quant",
            )
        )
    return out


def _fundamental_claims(pack: EvidencePack, bullish: bool) -> list[Claim]:
    sym, out = _sym(pack), []
    agent, stance = ("Bull", "bull") if bullish else ("Bear", "bear")
    roe, roe_pid = _fund_value(pack, "Return on equity")
    eg, eg_pid = _fund_value(pack, "Earnings growth (YoY)")
    rg, rg_pid = _fund_value(pack, "Revenue growth (YoY)")
    pe, pe_pid = _fund_value(pack, "Trailing P/E")
    de, de_pid = _fund_value(pack, "Debt/Equity")
    if bullish:
        if _num(roe) is not None and _num(roe) >= 15:  # type: ignore[operator]
            out.append(
                Claim(
                    f"{sym} return on equity is {roe}, a sign of efficient use of shareholder capital.",
                    stance,
                    agent,
                    [roe_pid],
                    0.4,
                    "fundamental",
                )
            )  # type: ignore[list-item]
        if _num(eg) is not None and _num(eg) >= 10:  # type: ignore[operator]
            out.append(Claim(f"{sym} earnings grew {eg} year on year.", stance, agent, [eg_pid], 0.5, "fundamental"))  # type: ignore[list-item]
        if _num(rg) is not None and _num(rg) >= 8:  # type: ignore[operator]
            out.append(Claim(f"{sym} revenue growth is {rg} year on year.", stance, agent, [rg_pid], 0.4, "fundamental"))  # type: ignore[list-item]
    else:
        if _num(pe) is not None and _num(pe) >= 40:  # type: ignore[operator]
            out.append(
                Claim(
                    f"{sym} trailing P/E is {pe}, a rich valuation that leaves little room for disappointment.",
                    stance,
                    agent,
                    [pe_pid],
                    0.4,
                    "fundamental",
                )
            )  # type: ignore[list-item]
        if _num(eg) is not None and _num(eg) < 0:  # type: ignore[operator]
            out.append(
                Claim(
                    f"{sym} earnings growth is {eg} year on year, i.e. profits are shrinking.", stance, agent, [eg_pid], 0.5, "fundamental"
                )
            )  # type: ignore[list-item]
        if _num(de) is not None and _num(de) >= 100 and pack.sector != "Financials":  # type: ignore[operator]
            out.append(Claim(f"{sym} debt/equity is {de}, a heavily leveraged balance sheet.", stance, agent, [de_pid], 0.4, "fundamental"))  # type: ignore[list-item]
    return out


def _news_claims(pack: EvidencePack, bullish: bool) -> list[Claim]:
    out = []
    agent, stance = ("Bull", "bull") if bullish else ("Bear", "bear")
    for item in pack.news:
        s = item.sentiment
        if (bullish and s >= 0.34) or (not bullish and s <= -0.34):
            tone = "Positive" if bullish else "Negative"
            category = "filing" if item.doc.kind is DocKind.FILING else "news"
            quoted = item.passage.text if category == "filing" else item.doc.title
            label = "filing" if category == "filing" else "report"
            out.append(
                Claim(
                    f'{tone} {label} from {item.doc.source_name}: "{quoted[:220]}"',
                    stance,
                    agent,
                    [item.passage.passage_id],
                    round(0.3 + 0.4 * abs(s) * item.credibility, 2),
                    category,
                )
            )
    return out[:3]


_MEAN_SENSITIVITY = sum(RATE_SENSITIVITY_PER_25BPS.get(m["sector"], 0.0) for m in UNIVERSE.values()) / len(UNIVERSE)


def _macro_claims(pack: EvidencePack) -> list[Claim]:
    out = []
    for ev in pack.macro:
        if ev.status is not Status.ACCEPTED:
            continue
        # Relative to the average stock, because the forecast is about beating the index.
        sens = RATE_SENSITIVITY_PER_25BPS.get(pack.sector, RATE_SENSITIVITY_PER_25BPS["Other"]) - _MEAN_SENSITIVITY
        effect = sens * (ev.bps / 25) * (1 if ev.kind == "rate_hike" else -1) * ev.weight
        if abs(effect) < 1e-3:
            continue
        stance = "bull" if effect > 0 else "bear"
        tone = "relatively supportive" if effect > 0 else "a relative headwind"
        out.append(
            Claim(
                f'Verified RBI policy move is {tone} for {pack.sector} stocks like {_sym(pack)} versus the wider market: "{ev.summary[:160]}"',
                stance,
                "Bull" if stance == "bull" else "Bear",
                [ev.passage_id],
                0.5,
                "macro",
            )
        )
    return out


def rule_based_bull(pack: EvidencePack) -> list[Claim]:
    return (
        _quant_claims(pack, True)
        + _fundamental_claims(pack, True)
        + _news_claims(pack, True)
        + [c for c in _macro_claims(pack) if c.stance == "bull"]
    )


def rule_based_bear(pack: EvidencePack) -> list[Claim]:
    claims = _quant_claims(pack, False) + _fundamental_claims(pack, False) + _news_claims(pack, False)
    f, sym = pack.features, _sym(pack)
    vol = f.get("vol_1y")
    p = pack.find(pack.price_passages, "annualised volatility")
    if vol is not None and p is not None and vol > 0.30:
        claims.append(
            Claim(
                f"{sym} annualised volatility is {pct(vol, signed=False)}, so short-term swings can easily overwhelm any edge.",
                "bear",
                "Bear",
                [p.passage_id],
                0.3,
                "quant",
            )
        )
    return claims + [c for c in _macro_claims(pack) if c.stance == "bear"]


def rule_based_skeptic(pack: EvidencePack) -> list[Claim]:
    f, sym, out = pack.features, _sym(pack), []
    check = pack.find(pack.official_passages, "price cross-check")
    if check is not None:
        out.append(Claim(f"Data check: {check.text}", "neutral", "Skeptic", [check.passage_id], 0.1, "model"))
    for p in pack.official_passages:
        if "corporate action" in p.text:
            out.append(
                Claim(
                    f"Official NSE record, context only (already reflected in the price, not a forecast signal): {p.text}",
                    "neutral",
                    "Skeptic",
                    [p.passage_id],
                    0.1,
                    "model",
                )
            )
    rsi = f.get("rsi_14")
    p = pack.find(pack.price_passages, "RSI")
    if rsi is not None and p is not None:
        if rsi >= 70:
            out.append(
                Claim(
                    f"{sym} 14-day RSI is {rsi:.1f}: overbought, so part of the good news may already be priced in.",
                    "bear",
                    "Skeptic",
                    [p.passage_id],
                    0.3,
                    "quant",
                )
            )
        elif rsi <= 30:
            out.append(
                Claim(
                    f"{sym} 14-day RSI is {rsi:.1f}: oversold, so the selling may be overdone and a bounce is possible.",
                    "bull",
                    "Skeptic",
                    [p.passage_id],
                    0.3,
                    "quant",
                )
            )
    beta = f.get("beta_1y")
    p = pack.find(pack.price_passages, "beta")
    if beta is not None and p is not None and beta > 1.15:
        out.append(
            Claim(
                f"{sym} beta to the {BENCHMARK_NAME} over 1 year is {beta:.2f}: it amplifies market moves, so a market-wide fall would hit it harder.",
                "neutral",
                "Skeptic",
                [p.passage_id],
                0.2,
                "quant",
            )
        )
    p = pack.find(pack.model_passages, "Brier")
    if p is not None:
        out.append(
            Claim(
                "Historical 4-week calls from this signal are noisy (see the desk's out-of-sample Brier score versus a coin flip), so the forecast stays modest.",
                "neutral",
                "Skeptic",
                [p.passage_id],
                0.2,
                "model",
            )
        )
    rel1 = f.get("rel_1m")
    p = pack.find(pack.price_passages, "1-month return")
    if rel1 is not None and p is not None and abs(rel1) > 0.05:
        out.append(
            Claim(
                f"{sym} 1-month return was {pct(f['ret_1m'])} versus {pct(f['idx_ret_1m'])} for the {BENCHMARK_NAME}; a short-term move this large often partly reverses.",
                "bear" if rel1 > 0 else "bull",
                "Skeptic",
                [p.passage_id],
                0.25,
                "quant",
            )
        )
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
        stance = item.get("stance") if item.get("stance") in ("bull", "bear", "neutral") else default_stance
        if role != "Skeptic":
            stance = default_stance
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
