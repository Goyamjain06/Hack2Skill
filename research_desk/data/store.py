"""Document store: every piece of evidence gets a stable, citable passage ID.

A claim is only as good as the passage it points to, so documents are split
into short passages (``<doc_id>#p<n>``) that agents must cite. Retrieval is a
small dependency-free BM25 so the desk runs anywhere.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Iterable

from research_desk.models import DocKind, Document, Passage

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOPWORDS = frozenset(
    "a an the and or of to in on for by with at from as is are was were be been it its this that "
    "these those over under than then into about after before during while has have had not no".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens used for term-overlap checks."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def make_doc_id(kind: DocKind, ticker: str | None, key: str) -> str:
    """Deterministic, readable ID, e.g. ``NEWS-INFY-3fa2c1d0``."""
    symbol = (ticker or "MKT").replace(".NS", "").replace("^", "")
    digest = hashlib.sha256(key.encode("utf-8", "ignore")).hexdigest()[:8]
    return f"{kind.value.upper()}-{symbol}-{digest}"


def split_passages(text: str, max_chars: int = 320) -> list[str]:
    """Split into passages: newlines are hard boundaries (one statistic per
    line stays individually citable); within a line, short sentence
    fragments are merged so each passage is a meaningful unit."""
    passages: list[str] = []
    for block in (text or "").splitlines():
        parts = [p.strip() for p in _SENTENCE_SPLIT.split(block) if p and p.strip()]
        buf = ""
        for part in parts:
            if buf and len(buf) + len(part) + 1 <= max_chars and (len(buf) < 60 or len(part) < 40):
                buf = f"{buf} {part}"
            else:
                if buf:
                    passages.append(buf)
                buf = part
        if buf:
            passages.append(buf)
    return passages


class DocumentStore:
    """In-memory store with passage-level retrieval."""

    def __init__(self) -> None:
        """Start empty."""
        self._docs: dict[str, Document] = {}
        self._passages: dict[str, Passage] = {}
        self._doc_passages: dict[str, list[str]] = {}
        self._tf: dict[str, Counter[str]] = {}
        self._df: Counter[str] = Counter()

    # ------------------------------------------------------------------ write
    def add(self, doc: Document) -> list[Passage]:
        """Add a document (once) and split it into citable passages."""
        if doc.doc_id in self._docs:
            return [self._passages[pid] for pid in self._doc_passages[doc.doc_id]]
        self._docs[doc.doc_id] = doc
        created: list[Passage] = []
        for i, text in enumerate(split_passages(doc.full_text), start=1):
            pid = f"{doc.doc_id}#p{i}"
            passage = Passage(passage_id=pid, doc_id=doc.doc_id, text=text)
            self._passages[pid] = passage
            tf = Counter(tokenize(text))
            self._tf[pid] = tf
            self._df.update(tf.keys())
            created.append(passage)
        self._doc_passages[doc.doc_id] = [p.passage_id for p in created]
        return created

    def add_many(self, docs: Iterable[Document]) -> None:
        """Add several documents."""
        for doc in docs:
            self.add(doc)

    # ------------------------------------------------------------------- read
    def __len__(self) -> int:
        """Number of documents."""
        return len(self._docs)

    def __contains__(self, doc_id: object) -> bool:
        """True if a document with this id is stored."""
        return doc_id in self._docs

    @property
    def documents(self) -> list[Document]:
        """All documents, in insertion order."""
        return list(self._docs.values())

    def get_doc(self, doc_id: str) -> Document | None:
        """Document by id, or ``None``."""
        return self._docs.get(doc_id)

    def get_passage(self, passage_id: str) -> Passage | None:
        """Passage by id (``<DOCID>#pN``), or ``None``."""
        return self._passages.get(passage_id)

    def doc_of_passage(self, passage_id: str) -> Document | None:
        """The document a passage belongs to, or ``None``."""
        passage = self._passages.get(passage_id)
        return self._docs.get(passage.doc_id) if passage else None

    def passages_of(self, doc_id: str) -> list[Passage]:
        """Passages of one document, in order."""
        return [self._passages[pid] for pid in self._doc_passages.get(doc_id, [])]

    def docs_for(self, ticker: str | None, include_market: bool = True) -> list[Document]:
        """Documents about ``ticker``, plus market-wide ones if ``include_market``."""
        return [d for d in self._docs.values() if d.ticker == ticker or (include_market and d.ticker is None)]

    # --------------------------------------------------------------- retrieve
    def search(
        self,
        query: str,
        k: int = 8,
        allowed_doc_ids: set[str] | None = None,
        k1: float = 1.4,
        b: float = 0.75,
    ) -> list[tuple[Passage, float]]:
        """BM25 over passages, optionally restricted to an allow-list of docs."""
        q_terms = tokenize(query)
        if not q_terms or not self._passages:
            return []
        n = len(self._passages)
        avg_len = sum(sum(tf.values()) for tf in self._tf.values()) / n
        scored: list[tuple[Passage, float]] = []
        for pid, tf in self._tf.items():
            passage = self._passages[pid]
            if allowed_doc_ids is not None and passage.doc_id not in allowed_doc_ids:
                continue
            length = sum(tf.values()) or 1
            score = 0.0
            for term in q_terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                score += idf * freq * (k1 + 1) / (freq + k1 * (1 - b + b * length / avg_len))
            if score > 0:
                scored.append((passage, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
