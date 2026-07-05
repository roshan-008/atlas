import pytest

from atlas.kernel.objects import ClaimStatus, Location, SourceSpan, Verdict, VerdictLabel
from atlas.kernel.provenance import make_provenance
from atlas.retrieval.loop import LoopResult
from atlas.tree.report import (
    NoveltyReport,
    NoveltyVerdict,
    ReportRenderError,
    ScopeStatement,
    build_atom_report,
    determine_verdict,
)
from atlas.kernel.objects import Claim


def make_claim(claim_id="c1") -> Claim:
    return Claim(
        claim_id=claim_id,
        mission_id="m1",
        atom_text="flow matching improves sample efficiency",
        status=ClaimStatus.PROPOSED,
        provenance=make_provenance("system"),
    )


def make_verdict(label, span_id="s1") -> Verdict:
    return Verdict(
        verdict_id=f"v_{span_id}_{label}",
        mission_id="m1",
        atom_text="atom",
        span_id=span_id,
        label=label,
        reviewer_model="deepseek-chat",
        provenance=make_provenance("system"),
    )


def make_span(span_id="s1", text="Flow matching is efficient.") -> SourceSpan:
    return SourceSpan.create(span_id, "doc1", Location(), text, "paper")


def make_loop_result(reason="SATURATION", iters=3) -> LoopResult:
    return LoopResult(candidates=(), stop_reason=reason, iterations_run=iters)


# --- determine_verdict -----------------------------------------------------


def test_no_entails_is_no_prior_art_found_in_scope():
    verdict = determine_verdict([make_verdict(VerdictLabel.NOT_ADDRESSED)], gated_span_ids={"s1"})
    assert verdict is NoveltyVerdict.NO_PRIOR_ART_FOUND_IN_SCOPE


def test_entails_only_is_prior_art_found():
    verdict = determine_verdict([make_verdict(VerdictLabel.ENTAILS)], gated_span_ids={"s1"})
    assert verdict is NoveltyVerdict.PRIOR_ART_FOUND


def test_entails_and_contradicts_is_partially_covered():
    verdicts = [make_verdict(VerdictLabel.ENTAILS, "s1"), make_verdict(VerdictLabel.CONTRADICTS, "s2")]
    verdict = determine_verdict(verdicts, gated_span_ids={"s1", "s2"})
    assert verdict is NoveltyVerdict.PARTIALLY_COVERED


def test_contradiction_only_is_partially_covered_not_silent_miss():
    verdict = determine_verdict([make_verdict(VerdictLabel.CONTRADICTS, "s1")], gated_span_ids={"s1"})
    assert verdict is NoveltyVerdict.PARTIALLY_COVERED


def test_ungated_span_entailment_does_not_count():
    """Law 1: an ungated span can never carry a claim into the report."""
    verdict = determine_verdict([make_verdict(VerdictLabel.ENTAILS, "s1")], gated_span_ids=set())
    assert verdict is NoveltyVerdict.NO_PRIOR_ART_FOUND_IN_SCOPE


# --- build_atom_report -------------------------------------------------


def test_build_atom_report_prior_art_found_includes_cited_spans():
    claim = make_claim()
    verdicts = [make_verdict(VerdictLabel.ENTAILS, "s1")]
    span = make_span("s1")
    report = build_atom_report(
        claim, verdicts, {"s1"}, {"s1": span}, make_loop_result(), queries=["q1", "q2"]
    )
    assert report.verdict is NoveltyVerdict.PRIOR_ART_FOUND
    assert len(report.cited_spans) == 1
    assert report.cited_spans[0].span_id == "s1"
    assert report.cited_spans[0].stance is VerdictLabel.ENTAILS


def test_build_atom_report_includes_contradicting_evidence():
    claim = make_claim()
    verdicts = [make_verdict(VerdictLabel.CONTRADICTS, "s1")]
    span = make_span("s1", text="This span states the opposite.")
    report = build_atom_report(
        claim, verdicts, {"s1"}, {"s1": span}, make_loop_result(), queries=["q1"]
    )
    assert report.verdict is NoveltyVerdict.PARTIALLY_COVERED
    assert report.cited_spans[0].stance is VerdictLabel.CONTRADICTS


def test_build_atom_report_no_prior_art_has_no_cited_spans():
    claim = make_claim()
    report = build_atom_report(claim, [], set(), {}, make_loop_result(), queries=["q1"])
    assert report.verdict is NoveltyVerdict.NO_PRIOR_ART_FOUND_IN_SCOPE
    assert report.cited_spans == ()


def test_build_atom_report_raises_if_span_missing_from_map():
    claim = make_claim()
    verdicts = [make_verdict(VerdictLabel.ENTAILS, "s1")]
    with pytest.raises(ReportRenderError):
        build_atom_report(claim, verdicts, {"s1"}, {}, make_loop_result(), queries=[])


def test_build_atom_report_scope_statement_reflects_loop_result():
    claim = make_claim()
    report = build_atom_report(
        claim, [], set(), {}, make_loop_result(reason="BUDGET", iters=4), queries=["q1", "q2", "q3"]
    )
    assert report.scope.stop_reason == "BUDGET"
    assert report.scope.iterations_run == 4
    assert "hit budget cap" in report.scope.render()


# --- rendering -----------------------------------------------------------


def test_scope_statement_render_saturation_wording():
    scope = ScopeStatement(
        corpora=("arxiv", "semantic_scholar"),
        date_cap="2024-01-01",
        queries=("a", "b"),
        iterations_run=3,
        stop_reason="SATURATION",
    )
    text = scope.render()
    assert "search saturated after 3 round(s)" in text
    assert "date-capped before 2024-01-01" in text


def test_novelty_report_render_markdown_contains_verdict_table_and_appendix():
    claim = make_claim()
    verdicts = [make_verdict(VerdictLabel.ENTAILS, "s1")]
    span = make_span("s1")
    atom_report = build_atom_report(
        claim, verdicts, {"s1"}, {"s1": span}, make_loop_result(), queries=["q1"]
    )
    report = NoveltyReport(mission_id="m1", atoms=(atom_report,))
    md = report.render_markdown()

    assert "# Novelty Report" in md
    assert "PRIOR_ART_FOUND" in md
    assert claim.atom_text in md
    assert "s1" in md
    assert "Appendix" in md
    assert claim.claim_id in md


def test_novelty_report_renders_rejected_extracted_claims():
    claim = make_claim()
    from atlas.tree.report import RejectedClaim

    report = NoveltyReport(
        mission_id="m1",
        atoms=(),
        rejected_claims=(
            RejectedClaim(
                claim=claim,
                reason="no exact supporting proposal span found",
                best_grounding_score=0.1,
            ),
        ),
    )
    md = report.render_markdown()
    assert "Rejected extracted claims" in md
    assert "no exact supporting proposal span found" in md


def test_report_never_emits_the_word_novel_as_a_verdict():
    """§6.1: the system never outputs 'novel'."""
    assert "NOVEL" not in [v.value for v in NoveltyVerdict]
