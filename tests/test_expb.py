"""Exp B scoring logic — offline. What's under test is id-matching across the
arXiv/S2 id split (the reason drill results were previously unscoreable), not the
live retrieval."""

from atlas.retrieval.search import Candidate

from bench.expb import ArmResult, _any_hit, _strict_hit, summarize
from bench.stage2 import Concept


_C = Concept(
    "x", "atom",
    canonical=("mixture of experts",), aliases=("moe",),
    key_arxiv_ids=("1701.06538",), acceptable_ids=("1701.06538", "2101.03961"),
)


def test_strict_matches_arxiv_sourced_versioned_id():
    cands = [Candidate("1701.06538v1", "t", "a", None, "arxiv")]
    assert _strict_hit(cands, _C) is True


def test_strict_matches_s2_candidate_via_external_arxiv_id():
    # the whole point of the arxiv_id field: an S2-native citation node whose
    # paper_id is a hash still scores because externalIds.ArXiv was captured.
    cands = [Candidate("hash123", "t", "a", None, "s2", arxiv_id="1701.06538")]
    assert _strict_hit(cands, _C) is True


def test_s2_candidate_without_external_id_does_not_match():
    cands = [Candidate("hash123", "t", "a", None, "s2", arxiv_id=None)]
    assert _strict_hit(cands, _C) is False


def test_any_acceptable_is_broader_than_strict():
    cands = [Candidate("2101.03961", "t", "a", None, "arxiv")]  # follow-up, not seminal
    assert _strict_hit(cands, _C) is False
    assert _any_hit(cands, _C) is True


def test_summarize_computes_primary_delta():
    rows = [
        ArmResult("a", "naive", 20, strict=False, any_acceptable=True),
        ArmResult("a", "drill", 40, strict=True, any_acceptable=True, n_drill_failed=1, n_drill_ok=9),
        ArmResult("a", "scoped", 5, strict=False, any_acceptable=False),
    ]
    s = summarize(rows)
    assert s["arms"]["naive"]["strict"] == 0
    assert s["arms"]["drill"]["strict"] == 1
    assert s["delta_strict_drill_minus_naive"] == 1
    assert s["drill_edges_failed"] == 1 and s["drill_edges_ok"] == 9
