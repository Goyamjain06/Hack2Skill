"""Risk limits, stress tests, calibration and compliance guardrails."""

import pytest

from research_desk.agents import guardrails
from research_desk.agents.explainer import explain
from research_desk.agents.risk import RiskManager
from research_desk.config import DISCLAIMER_EN, DISCLAIMER_HI, RiskLimits
from research_desk.forecasting import probability


def test_position_and_sector_limits_hold(baseline):
    limits = RiskLimits()
    pf = baseline.portfolio
    assert pf.gross_exposure <= limits.max_gross + 1e-9
    sectors: dict[str, float] = {}
    for p in pf.positions:
        assert p.weight <= limits.max_position + 1e-9
        sectors[p.sector] = sectors.get(p.sector, 0) + p.weight
    assert all(w <= limits.max_sector + 1e-9 for w in sectors.values())
    assert pf.cash_inr >= limits.capital_inr * (1 - limits.max_gross) - 1


def test_stress_losses_fit_drawdown_budget(baseline):
    for s in baseline.portfolio.stress_tests:
        assert s.within_limit, s


def test_only_positive_edge_names_are_held(baseline):
    for p in baseline.portfolio.positions:
        assert p.p_outperform >= 0.5 + RiskLimits().min_edge


def test_tight_budget_scales_exposure_down(snapshot, baseline):
    tight = RiskManager(RiskLimits(max_drawdown=0.01, min_edge=0.0))
    pf = tight.build(baseline.forecasts, snapshot.prices, snapshot.features)
    assert all(s.loss_pct >= -0.0101 for s in pf.stress_tests)


def test_probability_shrinkage():
    assert probability(5.0, 0.0) == 0.5
    assert 0.5 < probability(1.0, 0.5) < probability(1.0, 1.0)


@pytest.mark.parametrize(
    "bad",
    ["This is a guaranteed winner", "You should buy now", "It will definitely go up", "Strong buy, risk-free", "Double your money"],
)
def test_guardrails_rewrite_advice_language(bad):
    text, violations = guardrails.enforce(bad)
    assert violations
    assert DISCLAIMER_EN in text


def test_explanations_carry_disclaimer_in_both_languages(baseline):
    fc = baseline.forecasts[0]
    en, _ = explain(fc, "en")
    hi, _ = explain(fc, "hi")
    assert DISCLAIMER_EN in en and DISCLAIMER_HI in hi
    assert "%" in en and "%" in hi


def test_calibration_report_is_sane(baseline):
    cal = baseline.calibration
    assert 0 < cal.brier_model < 0.5
    assert cal.k in (0.25, 0.5, 0.75, 1.0)
    assert cal.n_test > 0
