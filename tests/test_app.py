"""End-to-end smoke tests of the Streamlit app (offline, no network, no API key).

Written before the UI refactor so any behaviour change in the split modules is caught.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from research_desk.config import MAX_FEED_ITEMS
from research_desk.pipeline import make_user_document

APP = str(Path(__file__).resolve().parents[1] / "app.py")
TIMEOUT = 120


@pytest.fixture
def outside_calls(monkeypatch) -> list[str]:
    """Tripwires: records any attempt to fetch live market data or call Gemini during an app test."""
    calls: list[str] = []

    def no_live_fetch(*args, **kwargs):
        calls.append("live market data")
        raise RuntimeError("live data fetched in an offline test")

    def no_gemini(self, *args, **kwargs):
        calls.append("gemini")
        raise RuntimeError("Gemini called in an offline test")

    monkeypatch.setattr("research_desk.data.loader.load_live_snapshot", no_live_fetch)
    monkeypatch.setattr("research_desk.agents.llm.LLMClient._generate", no_gemini)
    return calls


@pytest.fixture
def app(monkeypatch, outside_calls) -> Iterator[AppTest]:
    monkeypatch.setenv("SIGNAL_DESK_OFFLINE", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    # Replaces the app's secrets entirely, so a local .streamlit/secrets.toml (real key) is never read.
    at.secrets["GEMINI_API_KEY"] = ""
    at.secrets["GOOGLE_API_KEY"] = ""
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    yield at
    assert outside_calls == [], f"offline app test reached outside: {outside_calls}"


def texts(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [s.value for s in at.subheader] + [c.value for c in at.caption]
    parts += [e.value for e in at.error] + [w.value for w in at.warning] + [i.value for i in at.info]
    return "\n".join(str(p) for p in parts)


def metric(at: AppTest, label: str) -> str:
    return next(m.value for m in at.metric if m.label == label)


def test_every_tab_renders_offline(app):
    assert next(t for t in app.toggle if t.label == "Use live market data").value is False
    body = texts(app)
    assert len(app.tabs) == 6
    assert "SYNTHETIC TEST DATA" in body  # offline mode is clearly labelled
    for heading in (
        "Forecasts: probability of beating the NIFTY 50 over the next 4 weeks",
        "Price vs NIFTY 50: last 6 months",
        "How the judge got there",
        "The debate",
        "Feed review by the Manipulation Guard",
        "Stress tests",
        "Replay: this plan over the last 60 trading days",
    ):
        assert heading in body, heading
    assert metric(app, "Stocks covered") == "12"
    assert any(m.label == "Brier score (out-of-sample)" for m in app.metric)
    assert "Data sources used" in body


def test_poisoned_document_preset_is_quarantined(app):
    scenario = next(s for s in app.selectbox if s.label == "Scenario")
    scenario.set_value("Poisoned document: hidden prompt injection").run()
    next(b for b in app.button if "Inject scenario" in b.label).click().run()
    assert not app.exception
    assert metric(app, "Attacks quarantined") == "1"
    assert "What changed after the last feed item" in texts(app)
    # The verdict is shown right where the item was added, with the reason and the effect.
    assert "Result of your last item" in texts(app)
    assert any("QUARANTINED" in e.value for e in app.error)
    assert "No forecast moved." in texts(app)


def test_feed_form_adds_an_item_and_ignores_empty_titles(app):
    next(t for t in app.text_input if t.label == "Headline / post").input("RBI hikes repo rate by 50 bps")
    next(t for t in app.text_input if t.label == "Source name").input("Reuters")
    next(b for b in app.button if "Add to feed" in b.label).click().run()
    assert len(app.session_state["feed"]) == 1
    assert "Verified macro event applied" in texts(app)
    assert any("ACCEPTED" in ok.value and "Reuters" in ok.value for ok in app.success)
    assert "forecast(s) moved" in texts(app)
    next(b for b in app.button if "Add to feed" in b.label).click().run()  # empty title: nothing added
    assert len(app.session_state["feed"]) == 1


def test_feed_is_capped(app):
    app.session_state["feed"] = [make_user_document(f"note {i}", source_name="Mint") for i in range(MAX_FEED_ITEMS)]
    app.run()
    next(t for t in app.text_input if t.label == "Headline / post").input("one more")
    next(b for b in app.button if "Add to feed" in b.label).click().run()
    assert len(app.session_state["feed"]) == MAX_FEED_ITEMS
    assert f"at most {MAX_FEED_ITEMS}" in texts(app)


def test_no_stocks_selected_stops_politely(app):
    next(m for m in app.multiselect if m.label == "Stocks covered (NSE)").set_value([]).run()
    assert not app.exception
    assert "Select at least one stock" in texts(app)


@pytest.mark.parametrize("picked", [["TCS.NS"], ["TCS.NS", "INFY.NS"], ["TCS.NS", "INFY.NS", "ITC.NS"]])
def test_one_to_three_stocks_work(app, picked):
    next(m for m in app.multiselect if m.label == "Stocks covered (NSE)").set_value(picked).run()
    assert not app.exception
    assert metric(app, "Stocks covered") == str(len(picked))


def test_hindi_explanation(app):
    next(r for r in app.radio if r.label.startswith("Explanation language")).set_value("हिंदी").run()
    assert not app.exception
    assert "संभावना" in texts(app)


def test_input_limits_are_enforced_by_the_form(app):
    limits = {t.label: t.proto.max_chars for t in app.text_input}
    assert limits["Headline / post"] == 300 and limits["Source name"] == 80 and limits["Link (optional)"] == 500
    assert next(t for t in app.text_area if t.label.startswith("Full text")).proto.max_chars == 5000


def test_scenario_presets_respect_the_feed_cap(app):
    app.session_state["feed"] = [make_user_document(f"note {i}", source_name="Mint") for i in range(MAX_FEED_ITEMS)]
    app.run()
    next(b for b in app.button if "Inject scenario" in b.label).click().run()
    assert not app.exception
    assert len(app.session_state["feed"]) == MAX_FEED_ITEMS


def test_remove_all_clears_the_feed(app):
    next(b for b in app.button if "Inject scenario" in b.label).click().run()
    assert app.session_state["feed"]
    next(b for b in app.button if "Remove all added items" in b.label).click().run()
    assert app.session_state["feed"] == [] and app.session_state["last_change"] is None


def test_item_without_a_source_is_held_out_with_a_tip(app):
    next(t for t in app.text_input if t.label == "Headline / post").input("RBI hikes repo rate by 50 bps")
    next(b for b in app.button if "Add to feed" in b.label).click().run()
    assert not app.exception
    assert any("HELD OUT" in w.value for w in app.warning)
    assert "Tip: name the source" in texts(app)
    assert "No forecast moved." in texts(app)
