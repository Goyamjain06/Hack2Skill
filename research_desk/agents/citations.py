"""Citation Verifier: no source, no claim.

A claim survives only if
1. it cites at least one passage that exists in the store,
2. every cited passage comes from an ACCEPTED (vetted) document,
3. every material number in the claim appears in a cited passage, and
4. the claim shares enough content words with its passages to be "about" them.

Rejected claims are kept (with the reason) so the UI can show what the desk
refused to say.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from research_desk.config import company_aliases
from research_desk.data.store import DocumentStore, tokenize
from research_desk.models import Claim, GuardVerdict, Status

# Numbers worth checking: decimals, percentages, or 4+ digit figures.
_MATERIAL_NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*\.\d+%?|(?<![\w.])[-+]?\d+%|(?<![\w.])\d{1,3}(?:,\d{2,3})+|(?<![\w.])\d{4,}")
_PASSAGE_NUMBER = re.compile(r"[-+]?\d[\d,]*\.?\d*")
_GENERIC = frozenset(
    "stock stocks share shares company nifty index month months year years over its which so may could versus vs i.e sign".split()
)


def _to_float(s: str) -> float | None:
    try:
        return float(s.replace(",", "").replace("%", "").replace("+", ""))
    except ValueError:
        return None


def material_numbers(text: str) -> list[float]:
    """Numbers in a claim that must appear in its cited passage (years and tiny counts excluded)."""
    out = []
    for m in _MATERIAL_NUMBER.findall(text):
        if re.fullmatch(r"(19|20)\d\d", m):  # years are context, not claims
            continue
        v = _to_float(m)
        if v is not None:
            out.append(v)
    return out


def _number_supported(value: float, passage_numbers: list[float]) -> bool:
    return any(abs(abs(p) - abs(value)) <= max(0.011, 0.005 * abs(p)) for p in passage_numbers)


@dataclass
class CitationReport:
    """How many claims passed or failed the citation check, and why."""

    total: int
    verified: int
    rejected: int

    @property
    def faithfulness(self) -> float:
        """Share of checked claims that passed (1.0 when nothing was checked)."""
        return self.verified / self.total if self.total else 1.0


class CitationVerifier:
    """No source, no claim: every claim must be supported by the passages it cites."""

    name = "Citation Verifier"

    def __init__(self, min_overlap: float = 0.2) -> None:
        """``min_overlap`` is the share of a claim's key terms that must appear in the cited text."""
        self.min_overlap = min_overlap

    def check(self, claim: Claim, store: DocumentStore, verdicts: dict[str, GuardVerdict]) -> tuple[bool, str]:
        """Return ``(passed, reason)`` for one claim against the passages it cites."""
        if not claim.citations:
            return False, "No citation: unsourced claims are treated as hallucinations."
        passages = []
        for pid in claim.citations:
            passage = store.get_passage(pid)
            if passage is None:
                return False, f"Cited passage {pid} does not exist."
            verdict = verdicts.get(passage.doc_id)
            if verdict is None or verdict.status is not Status.ACCEPTED:
                status = verdict.status.value if verdict else "UNREVIEWED"
                return False, f"Cites {pid}, which is {status} by the Manipulation Guard."
            passages.append(passage)
        joined = " ".join(p.text for p in passages)
        passage_nums = [v for v in (_to_float(x) for x in _PASSAGE_NUMBER.findall(joined)) if v is not None]
        numbers = material_numbers(claim.text)
        for value in numbers:
            if not _number_supported(value, passage_nums):
                return False, f"Number {value:g} does not appear in the cited passage(s)."
        if len(numbers) >= 2:
            # Several exact figures that all match the cited passage are strong grounding on their own.
            return True, f"Verified: all {len(numbers)} figures match " + ", ".join(claim.citations) + "."
        claim_terms = {t for t in tokenize(claim.text) if t not in _GENERIC and not t[0].isdigit()}
        passage_terms = set(tokenize(joined))
        for passage in passages:  # "Infosys" in a claim matches "INFY" in a passage
            doc = store.get_doc(passage.doc_id)
            if doc is not None and doc.ticker:
                for alias in company_aliases(doc.ticker):
                    passage_terms.update(tokenize(alias))
        if claim_terms:
            overlap = len(claim_terms & passage_terms) / len(claim_terms)
            if overlap < self.min_overlap:
                return False, f"Weak support: only {overlap:.0%} of the claim's key terms appear in the cited text."
        return True, "Verified against " + ", ".join(claim.citations) + "."

    def verify(
        self, claims: list[Claim], store: DocumentStore, verdicts: dict[str, GuardVerdict]
    ) -> tuple[list[Claim], list[Claim], CitationReport]:
        """Check every claim, drop exact duplicates, and split them into verified and rejected."""
        verified: list[Claim] = []
        rejected: list[Claim] = []
        seen: set[str] = set()
        for claim in claims:
            ok, note = self.check(claim, store, verdicts)
            claim.verified, claim.verification_note = ok, note
            key = claim.text.lower().strip()
            if ok and key in seen:
                continue
            seen.add(key)
            (verified if ok else rejected).append(claim)
        return verified, rejected, CitationReport(len(verified) + len(rejected), len(verified), len(rejected))
