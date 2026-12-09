"""Citation Verifier: no source, no claim."""

import re

from research_desk.agents.citations import CitationVerifier, material_numbers
from research_desk.agents.guard import ManipulationGuard
from research_desk.data.store import DocumentStore
from research_desk.models import Claim, DocKind
from research_desk.pipeline import make_user_document


def setup():
    good = make_user_document(
        "Infosys Q2 profit rises 12.5% to INR 6,500 crore",
        source_name="Reuters",
        url="https://www.reuters.com/x",
    )
    bad = make_user_document("Infosys to the moon, multibagger 🚀", source_name="@pumper", kind=DocKind.SOCIAL)
    store = DocumentStore()
    store.add_many([good, bad])
    verdicts = ManipulationGuard().review(store.documents)
    return store, verdicts, store.passages_of(good.doc_id)[0].passage_id, store.passages_of(bad.doc_id)[0].passage_id


def test_supported_claim_passes():
    store, verdicts, good_pid, _ = setup()
    ok, note = CitationVerifier().check(Claim("Infosys profit rose 12.5% in Q2.", "bull", "Bull", [good_pid]), store, verdicts)
    assert ok, note


def test_uncited_claim_is_rejected():
    store, verdicts, _, _ = setup()
    ok, note = CitationVerifier().check(Claim("Infosys will rally.", "bull", "Bull", []), store, verdicts)
    assert not ok and "No citation" in note


def test_hallucinated_number_is_rejected():
    store, verdicts, good_pid, _ = setup()
    ok, note = CitationVerifier().check(Claim("Infosys profit rose 18.4% in Q2.", "bull", "Bull", [good_pid]), store, verdicts)
    assert not ok and "18.4" in note


def test_nonexistent_passage_is_rejected():
    store, verdicts, _, _ = setup()
    ok, _ = CitationVerifier().check(Claim("Infosys profit rose.", "bull", "Bull", ["NEWS-FAKE-0000#p1"]), store, verdicts)
    assert not ok


def test_citing_held_out_source_is_rejected():
    store, verdicts, _, bad_pid = setup()
    ok, note = CitationVerifier().check(Claim("Infosys is a multibagger.", "bull", "Bull", [bad_pid]), store, verdicts)
    assert not ok and "UNVERIFIED" in note


def test_off_topic_citation_is_rejected():
    store, verdicts, good_pid, _ = setup()
    ok, note = CitationVerifier().check(
        Claim("Rainfall forecasts for Kerala look excellent this monsoon season.", "bull", "Bull", [good_pid]), store, verdicts
    )
    assert not ok and "Weak support" in note


def test_material_numbers_ignore_years():
    assert material_numbers("In 2025 revenue rose 12.5% to 6,500 crore") == [12.5, 6500.0]


def test_pipeline_claims_are_all_cited(baseline):
    for analysis in baseline.analyses.values():
        for claim in analysis.forecast.verified_claims:
            assert claim.citations, claim.text
            for pid in claim.citations:
                assert baseline.store.get_passage(pid) is not None


def test_paraphrase_with_company_name_and_matching_figures_passes(baseline):
    store, verdicts = baseline.store, baseline.verdicts
    pack = baseline.analyses["INFY.NS"].pack
    p = pack.find(pack.price_passages, "6-month return")
    nums = re.findall(r"[-+]\d+\.\d+%", p.text)
    claim = Claim(
        f"Infosys delivered {nums[0]} over six months compared with {nums[1]} for the index.", "bear", "Bear (Gemini)", [p.passage_id]
    )
    ok, note = CitationVerifier().check(claim, store, verdicts)
    assert ok, note
    wrong = Claim(
        f"Infosys delivered {nums[0]} over six months compared with +99.99% for the index.", "bear", "Bear (Gemini)", [p.passage_id]
    )
    assert not CitationVerifier().check(wrong, store, verdicts)[0]
