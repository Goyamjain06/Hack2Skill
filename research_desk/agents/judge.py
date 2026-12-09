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
from research_desk.config import BENCHMARK_NAME, EVIDENCE_WEIGHTS, RATE_SENSITIVITY_PER_25BPS, ForecastConfig, RiskLimits
from research_desk.forecasting import CalibrationReport, probability, raw_score
from research_desk.models import Claim, Forecast, Status

SIGN = {"bull": 1.0, "bear": -1.0, "neutral": 0.0}


def horizon_end(days: int, start: date | None = None) -> str:
    """Calendar date roughly ``days`` trading days after ``start`` (weekends skipped)."""
    start_ts = pd.Timestamp(start or date.today())
    return pd.bdate_range(start=start_ts, periods=days + 1)[-1].strftime("%Y-%m-%d")


class JudgeAgent:
    """Turns the quant base rate and verified debate evidence into a calibrated probability."""

    name = "Judge"

    def __init__(self, cfg: ForecastConfig | None = None, limits: RiskLimits | None = None) -> None:
        """Use the default forecast settings and risk limits unless others are given."""
        self.cfg = cfg or ForecastConfig()
        self.limits = limits or RiskLimits()

    def raw_adjustments(self, pack: EvidencePack, verified: list[Claim]) -> tuple[float, float, list[str]]:
        """Uncentred debate and macro adjustments (the pipeline centres them across stocks)."""
        net = sum(SIGN[c.stance] * c.strength * EVIDENCE_WEIGHTS[c.category] for c in verified if c.category in EVIDENCE_WEIGHTS)
        debate = float(np.clip(self.cfg.debate_points_per_unit * net, -self.cfg.max_debate_adjustment, self.cfg.max_debate_adjustment))
        macro, notes = 0.0, []
        for ev in pack.macro:
            if ev.status is not Status.ACCEPTED:
                continue
            sens = RATE_SENSITIVITY_PER_25BPS.get(pack.sector, RATE_SENSITIVITY_PER_25BPS["Other"])
            macro += sens * (ev.bps / 25) * (1 if ev.kind == "rate_hike" else -1) * ev.weight
            age = f", {ev.age_days:.0f} days old, weight {ev.weight:.2f}" if ev.age_days >= 1 else ""
            notes.append(f"{ev.kind.replace('_', ' ')} {ev.bps} bps{age}")
        macro = float(np.clip(macro, -self.cfg.max_macro_adjustment, self.cfg.max_macro_adjustment))
        return debate, macro, notes

    def decide(
        self,
        pack: EvidencePack,
        verified: list[Claim],
        rejected: list[Claim],
        calibration: CalibrationReport,
        engine: str,
        debate_center: float = 0.0,
        macro_center: float = 0.0,
    ) -> Forecast:
        """``*_center`` = average adjustment across the stocks covered.

        The target is *relative* (beat the index these stocks belong to), so
        evidence that lifts every stock equally (e.g. upbeat coverage of all
        large caps, or a rate hike that hits the whole market) should not tilt
        any single forecast. Subtracting the cross-sectional average keeps the
        desk's forecasts centred near 50% on average, as they must be.
        """
        f = pack.features
        rel_dist = f.get("rel_dist_200dma", f.get("dist_200dma"))
        score = raw_score(f.get("rel_6m"), f.get("rel_1m"), rel_dist, f.get("vol_1y"))
        base = probability(score, calibration.k)

        debate_raw, macro_raw, macro_notes = self.raw_adjustments(pack, verified)
        cap_d, cap_m = self.cfg.max_debate_adjustment, self.cfg.max_macro_adjustment
        debate_adj = float(np.clip(debate_raw - debate_center, -cap_d, cap_d))
        macro_adj = float(np.clip(macro_raw - macro_center, -cap_m, cap_m))

        p = float(np.clip(base + debate_adj + macro_adj, self.cfg.prob_floor, self.cfg.prob_ceiling))
        relative = " relative to the other stocks covered" if debate_center else ""
        adjustments = [
            (f"Quant base rate: momentum, trend and reversal vs the index, shrunk toward 50% (k={calibration.k:.2f})", base - 0.5),
            (f"Debate: verified news, filing and fundamental claims{relative} (capped at ±5 pts)", debate_adj),
        ]
        if macro_notes:
            rel_m = ", relative to the market" if macro_center else ""
            adjustments.append(
                (f"Macro: verified {', '.join(macro_notes)} x {pack.sector} sensitivity{rel_m} (capped at ±6 pts)", macro_adj)
            )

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
