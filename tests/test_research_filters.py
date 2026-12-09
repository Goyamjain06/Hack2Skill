"""Researcher filters: stale news is not evidence for a 4-week call; user items are always considered."""

from datetime import timedelta

from research_desk.agents.guard import ManipulationGuard
from research_desk.agents.researcher import ResearchAgent
from research_desk.config import NEWS_MAX_AGE_DAYS
from research_desk.data.store import DocumentStore, make_doc_id
from research_desk.models import DocKind, Document, utcnow


def news(title: str, age_days: float) -> Document:
    return Document(
        doc_id=make_doc_id(DocKind.NEWS, "TCS.NS", title),
        kind=DocKind.NEWS,
        source_name="Reuters",
        title=title,
        text=title,
        ticker="TCS.NS",
        published=utcnow() - timedelta(days=age_days),
    )


def evidence_titles(*docs: Document) -> list[str]:
    store = DocumentStore()
    store.add_many(docs)
    verdicts = ManipulationGuard().review(list(docs))
    pack = ResearchAgent().build("TCS.NS", {}, store, verdicts, [])
    return [item.doc.title for item in pack.news]


def test_news_older_than_the_window_is_ignored():
    fresh = news("TCS wins large order from European bank", age_days=2)
    edge = news("TCS signs multi-year deal with UK insurer", age_days=NEWS_MAX_AGE_DAYS - 1)
    stale = news("TCS bags record contract from US retailer", age_days=NEWS_MAX_AGE_DAYS + 15)
    titles = evidence_titles(fresh, edge, stale)
    assert fresh.title in titles and edge.title in titles
    assert stale.title not in titles


def test_news_without_a_date_is_kept():
    undated = news("TCS expands partnership with Google Cloud", age_days=0)
    undated.published = None
    assert evidence_titles(undated) == [undated.title]
