from unittest.mock import patch

from atlas.agents.reviewer import (
    EntailmentJudgment,
    LineageRole,
    high_recall_relevance_filter,
    relevance_score,
    review_checklist,
    review_entailment,
    review_entailment_ensemble,
    review_high_recall_pipeline,
    review_lineage,
)
from atlas.kernel.objects import VerdictLabel


def test_review_entailment_returns_verdict_matching_judgment():
    judgment = EntailmentJudgment(label=VerdictLabel.ENTAILS, rationale="the span states this directly")
    with patch("atlas.agents.reviewer.complete_structured", return_value=judgment) as mock_call:
        verdict = review_entailment("flow matching improves efficiency", "s1", "span text", "m1")

    assert verdict.label is VerdictLabel.ENTAILS
    assert verdict.span_id == "s1"
    assert verdict.mission_id == "m1"
    assert verdict.atom_text == "flow matching improves efficiency"
    mock_call.assert_called_once()


def test_review_entailment_is_isolated_from_report_prose():
    """The prompt sent to the model must contain only the atom + span — no
    report identity, prior reasoning, or claimed stance."""
    judgment = EntailmentJudgment(label=VerdictLabel.NOT_ADDRESSED, rationale="irrelevant")
    with patch("atlas.agents.reviewer.complete_structured", return_value=judgment) as mock_call:
        review_entailment("atom text", "s1", "the span content", "m1")

    prompt = mock_call.call_args[0][0]
    assert "atom text" in prompt
    assert "the span content" in prompt
    assert "report" not in prompt.lower()
    assert "researcher" not in prompt.lower()


def test_review_checklist_makes_one_isolated_call_per_pair():
    judgment = EntailmentJudgment(label=VerdictLabel.CONTRADICTS, rationale="r")
    pairs = [
        ("atom one", "s1", "span one"),
        ("atom two", "s2", "span two"),
    ]
    with patch("atlas.agents.reviewer.complete_structured", return_value=judgment) as mock_call:
        verdicts = review_checklist(pairs, mission_id="m1")

    assert len(verdicts) == 2
    assert mock_call.call_count == 2
    assert [v.span_id for v in verdicts] == ["s1", "s2"]


def test_relevance_score_is_claim_token_recall_not_support():
    score = relevance_score(
        "low-rank adaptation improves transformer fine tuning",
        "LoRA introduces low-rank adaptation matrices for transformer fine tuning.",
    )
    assert score > 0.7


def test_high_recall_relevance_filter_keeps_large_frontier_not_top_five():
    pairs = []
    for i in range(60):
        text = "flow matching latent rollouts" if i in (5, 40) else f"unrelated paper {i}"
        pairs.append(("flow matching latent rollouts", f"s{i}", text))

    kept = high_recall_relevance_filter(
        "flow matching latent rollouts",
        pairs,
        min_keep=30,
        keep_fraction=0.5,
    )

    assert len(kept) == 30
    assert {p[1] for p in kept} >= {"s5", "s40"}


def test_review_high_recall_pipeline_filters_before_entailment_calls():
    judgment = EntailmentJudgment(label=VerdictLabel.ENTAILS, rationale="r")
    pairs = [("atom", f"s{i}", "atom" if i == 9 else "noise") for i in range(10)]
    with patch("atlas.agents.reviewer.complete_structured", return_value=judgment) as mock_call:
        verdicts = review_high_recall_pipeline(
            pairs,
            mission_id="m1",
            min_keep=3,
            keep_fraction=0.3,
        )

    assert len(verdicts) == 3
    assert mock_call.call_count == 3
    assert "s9" in {v.span_id for v in verdicts}


def test_review_lineage_uses_metadata_heuristics_before_llm():
    survey = review_lineage("atom", "span", title="A Survey of Efficient Transformers")
    assert survey.role is LineageRole.SURVEY

    original = review_lineage("atom", "span", title="Some Method", in_degree=3)
    assert original.role is LineageRole.ORIGINAL_SOURCE


def test_review_entailment_verdict_ids_are_unique():
    judgment = EntailmentJudgment(label=VerdictLabel.ENTAILS, rationale="r")
    with patch("atlas.agents.reviewer.complete_structured", return_value=judgment):
        v1 = review_entailment("atom", "s1", "span", "m1")
        v2 = review_entailment("atom", "s1", "span", "m1")
    assert v1.verdict_id != v2.verdict_id


def test_ensemble_flags_split_on_disagreement():
    judgments = [
        EntailmentJudgment(label=VerdictLabel.ENTAILS, rationale="r1"),
        EntailmentJudgment(label=VerdictLabel.CONTRADICTS, rationale="r2"),
    ]
    with patch("atlas.agents.reviewer.complete_structured", side_effect=judgments):
        v1, v2, split = review_entailment_ensemble(
            "atom", "s1", "span", "m1", models=("model-a", "model-b")
        )
    assert split is True
    assert v1.label is VerdictLabel.ENTAILS
    assert v2.label is VerdictLabel.CONTRADICTS
    assert v1.reviewer_model == "model-a"
    assert v2.reviewer_model == "model-b"


def test_ensemble_no_split_on_agreement():
    judgment = EntailmentJudgment(label=VerdictLabel.ENTAILS, rationale="r")
    with patch("atlas.agents.reviewer.complete_structured", return_value=judgment):
        _, _, split = review_entailment_ensemble("atom", "s1", "span", "m1")
    assert split is False
