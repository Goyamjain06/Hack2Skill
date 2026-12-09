"""Judge agent: weighs only *verified* claims and commits to a probability.

The probability is computed by transparent arithmetic, never by an LLM, so
no document or prompt can talk the desk into a 99% call:

    p = quant base rate (calibrated, shrunk toward 50%)
      + debate adjustment (verified news / fundamental / filing evidence, capped)
      + macro adjustment  (verified policy events x documented sector sensitivity, capped)
    clipped to [30%, 70%]
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from research_desk.agents.researcher import EvidencePack
from research_desk.config import BENCHMARK_NAME, RATE_SENSITIVITY_PER_25BPS, ForecastConfig, RiskLimits
from research_desk.forecasting import CalibrationReport, probability, raw_score
from research_desk.models import Claim, Forecast, Status

CATEGORY_WEIGHT = {"news": 1.0, "filing": 1.2, "fundamental": 0.8, "llm": 0.5}
SIGN = {"bull": 1.0, "bear": -1.0, "neutral": 0.0}


def horizon_end(days: int, start: date | None = None) -> str:
    start_ts = pd.Timestamp(start or date.today())
    return pd.bdate_range(start=start_ts, periods=days + 1)[-1].strftime("%Y-%m-%d")


class JudgeAgent:
    name = "Judge"

    def __init__(self, cfg: ForecastConfig | None = None, limits: RiskLimits | None = None) -> None:
        self.cfg = cfg or ForecastConfig()
        self.limits = limits or RiskLimits()

    def decide(
        self,
        pack: EvidencePack,
        verified: list[Claim],
        rejected: list[Claim],
        calibration: CalibrationReport,
        engine: str,
    ) -> Forecast:
        f = pack.features
        score = raw_score(f.get("rel_6m"), f.get("rel_1m"), f.get("dist_200dma"), f.get("vol_1y"))
        base = probability(score, calibration.k)

        net = sum(SIGN[c.stance] * c.strength * CATEGORY_WEIGHT[c.category] for c in verified if c.category in CATEGORY_WEIGHT)
        debate_adj = float(np.clip(0.015 * net, -self.cfg.max_debate_adjustment, self.cfg.max_debate_adjustment))

        macro_adj = 0.0
        macro_notes = []
        for ev in pack.macro:
            if ev.status is not Status.ACCEPTED:
                continue
            sens = RATE_SENSITIVITY_PER_25BPS.get(pack.sector, RATE_SENSITIVITY_PER_25BPS["Other"])
            delta = sens * (ev.bps / 25) * (1 if ev.kind == "rate_hike" else -1)
            macro_adj += delta
            macro_notes.append(f"{ev.kind.replace('_', ' ')} {ev.bps} bps")
        macro_adj = float(np.clip(macro_adj, -self.cfg.max_macro_adjustment, self.cfg.max_macro_adjustment))

        p = float(np.clip(base + debate_adj + macro_adj, self.cfg.prob_floor, self.cfg.prob_ceiling))
        adjustments = [
            (f"Quant base rate: momentum, trend and reversal, shrunk toward 50% (k={calibration.k:.2f})", base - 0.5),
            ("Debate: verified news, filing and fundamental claims (capped at ±5 pts)", debate_adj),
        ]
        if macro_notes:
            adjustments.append((f"Macro: verified {', '.join(macro_notes)} x {pack.sector} sensitivity (capped at ±6 pts)", macro_adj))

        bulls = sorted((c for c in verified if c.stance == "bull"), key=lambda c: c.strength, reverse=True)
        bears = sorted((c for c in verified if c.stance == "bear"), key=lambda c: c.strength, reverse=True)
        lean = "leans toward outperforming" if p >= 0.5 else "leans toward underperforming"
        parts = []
        if bulls:
            parts.append(f"Strongest bull point: {bulls[0].text}")
        if bears:
            parts.append(f"Strongest bear point: {bears[0].text}")
        parts.append(
            f"Weighing {len(verified)} verified claims ({len(bulls)} bull, {len(bears)} bear) and discarding "
            f"{len(rejected)} that failed citation checks, the judge estimates a {p:.0%} chance that {pack.name} "
            f"beats the {BENCHMARK_NAME} over the next {self.cfg.horizon_days} trading days, so the desk {lean}."
        )
        if pack.held_out:
            parts.append(f"{len(pack.held_out)} unverified or hostile item(s) were kept out of this decision.")

        invalidation = []
        price, dma = f.get("last_price"), f.get("dma_200")
        if dma:
            if price and price >= dma:
                invalidation.append(f"A close below the 200-day average (INR {dma:.2f}) would break the uptrend.")
            else:
                invalidation.append(f"A sustained move back above the 200-day average (INR {dma:.2f}) would weaken the bear case.")
        if price and p >= 0.5:
            invalidation.append(
                f"A fall to INR {price * (1 - self.limits.stop_loss):.2f} triggers the paper stop-loss ({self.limits.stop_loss:.0%})."
            )
        if any("high_impact_uncorroborated" in v.flags for _, v in pack.held_out):
            invalidation.append("If an exchange filing confirms a held-out allegation, the forecast will be re-run and cut.")
        invalidation.append("A surprise RBI policy decision or a market-wide sell-off would change the picture.")

        return Forecast(
            ticker=pack.ticker,
            name=pack.name,
            sector=pack.sector,
            p_outperform=round(p, 4),
            horizon_days=self.cfg.horizon_days,
            benchmark=BENCHMARK_NAME,
            created_at=pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M IST"),
            horizon_end=horizon_end(self.cfg.horizon_days),
            base_probability=round(base, 4),
            adjustments=[(label, round(v, 4)) for label, v in adjustments],
            thesis=" ".join(parts),
            invalidation=invalidation,
            verified_claims=verified,
            rejected_claims=rejected,
            held_out_docs=[d.doc_id for d, _ in pack.held_out],
            last_price=price,
            engine=engine,
        )
