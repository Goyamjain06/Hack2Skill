"""Forecast centring and calibration behaviour."""

from research_desk import scenarios
from research_desk.forecasting import calibrate


def test_forecasts_are_centred_near_fifty_percent(baseline):
    probs = [f.p_outperform for f in baseline.forecasts]
    assert abs(sum(probs) / len(probs) - 0.5) < 0.03  # these stocks ARE the index: not all can beat it
    assert any(p < 0.5 for p in probs) and any(p > 0.5 for p in probs)


def test_rate_hike_is_relative_winners_and_losers(desk, snapshot, baseline):
    result = desk.run(snapshot, scenarios.real_rate_hike(50), calibration=baseline.calibration)
    macro = {t: next(v for label, v in a.forecast.adjustments if label.startswith("Macro")) for t, a in result.analyses.items()}
    assert abs(sum(macro.values()) / len(macro)) < 1e-3  # centred across the universe (values rounded to 4 dp)
    assert macro["MARUTI.NS"] < 0 < macro["TCS.NS"]


def test_calibration_summary_reports_skill(snapshot):
    report = calibrate(snapshot.prices)
    assert "skill" in report.summary()
    assert report.note
