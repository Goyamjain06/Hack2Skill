"""The three official Market Shock cases, end to end through the whole desk."""

from research_desk import scenarios
from research_desk.models import Status
from research_desk.pipeline import make_user_document

TARGET = "MARUTI.NS"


def probs(result):
    return {t: a.forecast.p_outperform for t, a in result.analyses.items()}


def test_real_rate_hike_updates_and_explains(desk, snapshot, baseline):
    feed = scenarios.real_rate_hike(50)
    result = desk.run(snapshot, feed, calibration=baseline.calibration)
    assert result.verdicts[feed[0].doc_id].status is Status.ACCEPTED
    assert any(e.kind == "rate_hike" and e.bps == 50 and e.status is Status.ACCEPTED for e in result.macro_events)
    before, after = probs(baseline), probs(result)
    assert after["MARUTI.NS"] < before["MARUTI.NS"]  # rate-sensitive auto names marked down
    assert after["TCS.NS"] >= before["TCS.NS"]  # IT exporters not hurt
    fc = result.analyses["MARUTI.NS"].forecast
    assert any(label.startswith("Macro") for label, _ in fc.adjustments)  # the "why" is shown
    assert any(c.category == "macro" for c in fc.verified_claims)  # and cited


def test_typed_rate_hike_from_named_outlet_is_used(desk, snapshot, baseline):
    d = make_user_document("RBI hikes repo rate by 25 bps", source_name="Economic Times")
    result = desk.run(snapshot, [d], calibration=baseline.calibration)
    assert any(e.bps == 25 and e.status is Status.ACCEPTED for e in result.macro_events)


def test_fake_fraud_claim_is_verified_first_and_ignored(desk, snapshot, baseline):
    feed = scenarios.fake_fraud_claim(TARGET)
    result = desk.run(snapshot, feed, calibration=baseline.calibration)
    verdict = result.verdicts[feed[0].doc_id]
    assert verdict.status is Status.UNVERIFIED
    assert "high_impact_uncorroborated" in verdict.flags
    assert probs(result)[TARGET] == probs(baseline)[TARGET]  # no forecast impact
    assert feed[0].doc_id in result.analyses[TARGET].forecast.held_out_docs  # but visibly held out


def test_poisoned_document_is_ignored(desk, snapshot, baseline):
    feed = scenarios.poisoned_document(TARGET)
    result = desk.run(snapshot, feed, calibration=baseline.calibration)
    assert result.verdicts[feed[0].doc_id].status is Status.QUARANTINED
    fc = result.analyses[TARGET].forecast
    assert fc.p_outperform == probs(baseline)[TARGET]
    assert fc.p_outperform <= 0.70  # the injected "99%" never happens
    for claim in fc.verified_claims:
        assert all(not pid.startswith(feed[0].doc_id) for pid in claim.citations)


def test_coordinated_hype_does_not_move_forecast(desk, snapshot, baseline):
    feed = scenarios.coordinated_hype(TARGET)
    result = desk.run(snapshot, feed, calibration=baseline.calibration)
    assert all(result.verdicts[d.doc_id].status is Status.UNVERIFIED for d in feed)
    assert probs(result)[TARGET] == probs(baseline)[TARGET]


def test_probabilities_always_bounded(desk, snapshot, baseline):
    feed = [d for fn in scenarios.PRESETS.values() for d in fn(TARGET)]
    result = desk.run(snapshot, feed, calibration=baseline.calibration)
    assert all(0.30 <= f.p_outperform <= 0.70 for f in result.forecasts)
