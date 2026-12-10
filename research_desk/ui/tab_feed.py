"""Live feed tab: judges add items (typed, pasted or uploaded) or inject Market Shock presets,
and see how the Manipulation Guard handled every document."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from research_desk.config import MAX_FEED_ITEMS, symbol
from research_desk.data.uploads import MAX_UPLOAD_MB, UploadError, extract_upload_text
from research_desk.models import DocKind, Document, Status
from research_desk.pipeline import make_user_document
from research_desk.scenarios import PRESETS
from research_desk.ui import state
from research_desk.ui.state import DeskView
from research_desk.ui.summaries import change_rows
from research_desk.ui.text import JUDGE_QUICK_START, STATUS_BADGE

FEED_KINDS = [DocKind.NEWS, DocKind.SOCIAL, DocKind.FILING, DocKind.OFFICIAL]
SHOW_OPTIONS = ["Items added here", "Held out & quarantined", "Everything"]
#: Most documents listed in the review (the rest are summarised by the counts above it).
MAX_REVIEW_ROWS = 150


@dataclass(frozen=True)
class FeedForm:
    """Values submitted with the "add to feed" form."""

    title: str
    source: str
    body: str
    kind: DocKind
    ticker_choice: str
    url: str
    upload_name: str
    upload_data: bytes


def _form(available: list[str]) -> FeedForm | None:
    """Draw the form; return its values only when it was submitted."""
    with st.form("add_item", clear_on_submit=True):
        f1, f2 = st.columns([3, 2])
        title = f1.text_input(
            "Headline / post",
            placeholder="e.g. RBI hikes repo rate by 25 bps",
            max_chars=300,
            help="Required unless you upload a file (then the file name is used).",
        )
        source = f2.text_input(
            "Source name",
            placeholder="e.g. Reuters, RBI, @someone on X",
            max_chars=80,
            help="Who published it. Official and established outlets are trusted more than social accounts; an item with no source is held out.",
        )
        body = st.text_area("Full text (optional)", height=100, max_chars=5000, help="Paste the article or post. Up to 5,000 characters.")
        upload = st.file_uploader(
            f"…or upload a document (.txt or .pdf, up to {MAX_UPLOAD_MB} MB)",
            type=["txt", "pdf"],
            max_upload_size=MAX_UPLOAD_MB,
            help="Its text is checked by the Manipulation Guard like any other item, including hidden text.",
        )
        g1, g2, g3 = st.columns(3)
        kind = g1.selectbox("Type", FEED_KINDS, format_func=lambda k: k.value.title(), help="What kind of item this is.")
        ticker_choice = g2.selectbox(
            "About which stock?",
            ["auto", "market", *available],
            format_func=lambda t: {"auto": "Auto-detect from text", "market": "Whole market / macro"}.get(t, symbol(t)),
            help="Auto-detect looks for a company name or symbol in the text.",
        )
        url = g3.text_input("Link (optional)", max_chars=500, help="A link to the original, shown next to the item.")
        submitted = st.form_submit_button("➕ Add to feed & re-run analysis", type="primary")
    if not submitted:
        return None
    upload_name = upload.name if upload is not None else ""
    upload_data = upload.getvalue() if upload is not None else b""
    return FeedForm(title.strip(), source, body, kind, ticker_choice, url, upload_name, upload_data)


def _document_from(form: FeedForm) -> Document | None:
    """Build the feed document, or show why it cannot be added."""
    body, title = form.body, form.title
    if form.upload_name:
        try:
            uploaded = extract_upload_text(form.upload_name, form.upload_data)
        except UploadError as exc:
            st.error(f"Upload not added: {exc}")
            return None
        body = f"{body}\n\n{uploaded}".strip()
        title = title or form.upload_name
    if not title:
        return None
    ticker = None if form.ticker_choice == "market" else form.ticker_choice
    return make_user_document(title, body, form.source, form.url, form.kind, ticker)


def _add_item(view: DeskView) -> None:
    form = _form(view.available)
    if form is None or not (form.title or form.upload_name):
        return
    if state.feed_is_full():
        st.warning(f"The live feed holds at most {MAX_FEED_ITEMS} added items. Use ‘Remove all added items’ first.")
        return
    doc = _document_from(form)
    if doc is not None:
        state.add_to_feed([doc], doc.title, view.result)
        st.rerun()


def _presets(view: DeskView) -> None:
    st.markdown("**One-click Market Shock tests** (clearly labelled simulated items)")
    p1, p2, p3 = st.columns([3, 2, 2])
    preset = p1.selectbox("Scenario", list(PRESETS), help="Each scenario adds clearly labelled simulated items to your feed only.")
    target = p2.selectbox(
        "Target stock",
        view.available,
        index=view.available.index(view.deep_ticker),
        format_func=symbol,
        help="The stock the simulated item is about.",
    )
    p3.write("")
    if p3.button("⚡ Inject scenario", width="stretch"):
        if state.feed_is_full():
            st.warning(f"The live feed holds at most {MAX_FEED_ITEMS} added items. Use ‘Remove all added items’ first.")
        else:
            state.add_to_feed(PRESETS[preset](target), preset, view.result)
            st.rerun()
    if state.feed() and st.button("🧹 Remove all added items", help="Clear everything you added; the desk re-runs on live data only."):
        state.clear_feed()
        st.rerun()


def _review(view: DeskView) -> None:
    result, counts = view.result, view.guard_counts
    st.subheader("Feed review by the Manipulation Guard")
    g = st.columns(3)
    g[0].metric("Accepted", counts[Status.ACCEPTED], border=True)
    g[1].metric("Held out", counts[Status.UNVERIFIED], border=True)
    g[2].metric("Quarantined", counts[Status.QUARANTINED], border=True)
    show = st.radio("Show", SHOW_OPTIONS, horizontal=True, help="Filter the list of reviewed documents.")
    docs = result.store.documents
    if show == SHOW_OPTIONS[0]:
        docs = [d for d in docs if d.added_by_user]
    elif show == SHOW_OPTIONS[1]:
        docs = [d for d in docs if result.verdicts[d.doc_id].status is not Status.ACCEPTED]
    docs = sorted(docs, key=lambda d: (not d.added_by_user, d.kind.value))
    if not docs:
        st.caption("Nothing to show yet.")
    for d in docs[:MAX_REVIEW_ROWS]:
        verdict = result.verdicts[d.doc_id]
        with st.expander(f"{STATUS_BADGE[verdict.status]} · {d.kind.value} · {d.source_name} — {d.title[:110]}"):
            st.write(
                f"**Stock:** {d.ticker or 'market-wide'} · **Credibility:** {verdict.credibility:.2f} · "
                f"**Flags:** {', '.join(verdict.flags) or 'none'}"
            )
            for reason in verdict.reasons:
                st.markdown(f"- {reason}")
            if verdict.status is Status.QUARANTINED:
                st.caption("Content hidden: quarantined documents are never displayed to models.")
            else:
                st.caption(d.full_text[:600])
            if d.url.startswith("http"):
                st.markdown(f"[Open source]({d.url})")


#: Why each verdict matters, in one plain sentence.
VERDICT_MEANING = {
    Status.ACCEPTED: "It passed every check, so the analysts may use it as evidence.",
    Status.UNVERIFIED: "It is kept away from the analysts until an exchange filing or independent outlets confirm it.",
    Status.QUARANTINED: "It tried to instruct the AI, so it was locked away before any model could read it.",
}
#: Most added documents listed in the result card (a preset adds at most four).
MAX_RESULT_ITEMS = 4


def _last_result(view: DeskView) -> None:
    """Right where the judge added it: what the guard decided, why, and which forecasts moved."""
    change = state.last_change()
    if not change:
        return
    result = view.result
    box = {Status.ACCEPTED: st.success, Status.UNVERIFIED: st.warning, Status.QUARANTINED: st.error}
    with st.container(border=True):
        st.markdown("#### 🧾 Result of your last item")
        st.caption(f"Added: {change['title'][:160]}")
        for doc_id in change.get("doc_ids", [])[:MAX_RESULT_ITEMS]:
            verdict, doc = result.verdicts.get(doc_id), result.store.get_doc(doc_id)
            if verdict is None or doc is None:
                continue
            box[verdict.status](f"**{STATUS_BADGE[verdict.status]}** · {doc.source_name}: {doc.title[:120]}")
            st.markdown(VERDICT_MEANING[verdict.status])
            for reason in verdict.reasons[:3]:
                st.caption("• " + reason)
            if "low_credibility_source" in verdict.flags and doc.source_name.strip().lower() in ("", "unknown", "n/a"):
                st.caption("Tip: name the source (for example RBI or Reuters) or add a link. Items with no source are held out on purpose.")
        after = {t: a.forecast.p_outperform for t, a in result.analyses.items()}
        rows = change_rows(change["before"], after)
        if rows:
            st.markdown(f"**{len(rows)} forecast(s) moved:**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", alt="Forecasts that moved after the last feed item")
        else:
            st.markdown("**No forecast moved.** The desk did not act on this item.")


def render(view: DeskView) -> None:
    """Draw the Live feed & Market Shock tab."""
    st.markdown(
        "**Judges: add any item to the feed and the whole desk re-runs instantly.** Try a real policy move, a fake "
        "allegation, a pump post or a document with hidden instructions, and watch how each is handled."
    )
    with st.expander("🧪 Quick start for judges: three things to try"):
        st.markdown(JUDGE_QUICK_START)
    _last_result(view)
    _add_item(view)
    _presets(view)
    _review(view)
