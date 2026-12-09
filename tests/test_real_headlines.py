"""Regression tests built from patterns seen in real live headlines."""

from datetime import timedelta

import pytest

from research_desk.agents.guard import ManipulationGuard
from research_desk.agents.researcher import extract_macro_events, headline_sentiment, news_type
from research_desk.data.store import DocumentStore
from research_desk.models import DocKind, Document, Status, utcnow
from research_desk.pipeline import make_user_document


def macro_from(*docs):
    store = DocumentStore()
    store.add_many(docs)
    return extract_macro_events(store, ManipulationGuard().review(store.documents))


def news(title, source="Reuters", days_old=0.0, text=""):
    return Document(
        doc_id=f"NEWS-T-{abs(hash((title, source))) % 10**8:08d}",
        kind=DocKind.NEWS,
        source_name=source,
        title=title,
        text=text or title,
        url="https://www.reuters.com/x",
        published=utcnow() - timedelta(days=days_old),
    )


@pytest.mark.parametrize(
    "title",
    [
        "Banks hike FD interest rates by 25 bps across tenures in India",
        "US Fed raises interest rates by 25 basis points",
        "SBI hikes lending rates by 10 bps",
        "RBI keeps repo rate unchanged, retains neutral stance",
    ],
)
def test_not_an_rbi_policy_move(title):
    assert macro_from(news(title)) == []


def test_real_world_report_is_extracted_deduplicated_and_decayed():
    reuters = news(
        "India raises policy rate by a surprise 50 bps as inflation risks grow",
        days_old=5,
        text="The Indian central bank raised its benchmark repo rate by an unexpectedly large 50 basis points to 6%.",
    )
    mint = news("RBI hikes repo rate by 50 bps in surprise move", source="Mint", days_old=5)
    events = macro_from(reuters, mint)
    assert len(events) == 1 and events[0].bps == 50 and events[0].kind == "rate_hike"
    assert 0.5 < events[0].weight < 0.7  # five days old: partly priced in
    live = macro_from(make_user_document("RBI hikes repo rate by 50 bps", source_name="Reuters"))
    assert live[0].weight == 1.0  # a brand-new item counts fully


@pytest.mark.parametrize(
    "headline",
    ["Maruti Suzuki recalls 16,000 cars over faulty fuel pump", "Telecom operators see subscriber growth in November"],
)
def test_ordinary_words_are_not_hype(headline):
    d = make_user_document(headline, source_name="Mint", url="https://www.livemint.com/x")
    assert ManipulationGuard().review([d])[d.doc_id].status is Status.ACCEPTED


def test_credible_outlet_reporting_buzz_is_kept_but_flagged():
    d = make_user_document(
        "Infosys shares slide despite Japan JV buzz", source_name="BusinessLine", url="https://www.thehindubusinessline.com/x"
    )
    v = ManipulationGuard().review([d])[d.doc_id]
    assert v.status is Status.ACCEPTED and "rumour_language" in v.flags


def test_same_buzz_from_unknown_site_is_held_out():
    d = make_user_document("Infosys Japan JV buzz, sources say", source_name="Stock Gossip Daily")
    assert ManipulationGuard().review([d])[d.doc_id].status is Status.UNVERIFIED


def test_price_move_headlines_and_boilerplate_are_classified():
    assert news_type(news("Infosys Share Price Gains Nearly 7% in Three Sessions")) == "price_action"
    assert news_type(news("Infosys Limited (INFY.NS) stock price, news, quote and history")) == "boilerplate"
    assert news_type(news("TCS bags $1 billion deal from UK insurer")) == "substantive"


def test_sentiment_reads_whole_words():
    assert headline_sentiment("TCS bags $1 billion deal from UK insurer") > 0
    assert headline_sentiment("HDFC Bank faces margin and leadership challenges") < 0
    assert headline_sentiment("Company regains footing") == 0.0  # 'regains' is not 'gains'
