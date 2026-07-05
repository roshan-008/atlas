from atlas.eval.retro_novelty.schema import ConditionRow, RetroCase
from atlas.eval.run_eval import score_eval


def test_eval_reports_clean_subset_recall_and_fabrication():
    cases = [
        RetroCase(case_id="p", proposal="x", gold_label="PRIOR_ART",
                  acceptable_paper_ids=["paper"], recognition_by_model={"m": False}),
        RetroCase(case_id="c", proposal="y", gold_label="NO_PRIOR_ART",
                  acceptable_paper_ids=[], control=True,
                  recognition_by_model={"m": False}),
    ]
    rows = [
        ConditionRow(case_id="p", condition="atlas", model="m",
                     predicted_label="PRIOR_ART", surfaced_paper_ids=["paper"],
                     cited_paper_ids=["paper"], valid_paper_ids=["paper"],
                     researcher_reviewer_disagreed=True),
        ConditionRow(case_id="c", condition="atlas", model="m",
                     predicted_label="NO_PRIOR_ART"),
    ]
    score = score_eval(cases, rows)
    assert score["atlas"]["clean"]["verdict_accuracy"] == 1.0
    assert score["atlas"]["clean"]["prior_art_recall"] == 1.0
    assert score["atlas"]["clean"]["fabricated_citation_rate"] == 0.0
    assert score["dataset"]["clean_cases"] == 2
