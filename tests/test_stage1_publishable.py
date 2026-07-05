from bench.gold_titles import title_equivalent
from bench.stage1_publishable import score_rows, summarize
from bench.stage2 import GROUND_TRUTH


def _concept(idea_id):
    return next(concept for concept in GROUND_TRUTH if concept.idea_id == idea_id)


def test_title_equivalent_separates_strict_from_any():
    concept = _concept("instruction_tuning")

    assert title_equivalent(
        concept,
        "Scaling Instruction-Finetuned Language Models",
        strict=True,
    )
    assert not title_equivalent(
        concept,
        "Finetuned Language Models Are Zero-Shot Learners",
        strict=True,
    )
    assert title_equivalent(
        concept,
        "Finetuned Language Models Are Zero-Shot Learners",
        strict=False,
    )


def test_publishable_scoring_applies_point_in_time_and_title_equivalence():
    rows = [
        {
            "idea_id": "dropout",
            "pool_size": 3,
            "pool": [
                {"key": "2501.00001", "title": "Future Dropout Survey"},
                {
                    "key": "s2_hash",
                    "title": "Dropout: a simple way to prevent neural networks from overfitting",
                },
                {
                    "key": "1207.0580",
                    "title": "Improving neural networks by preventing co-adaptation of feature detectors",
                },
            ],
        }
    ]

    exact = score_rows(rows, metric="exact", point_in_time=True, title_equiv=False)
    title = score_rows(rows, metric="title", point_in_time=True, title_equiv=True)

    assert exact[0].strict_rank == 2  # future paper removed, arXiv id remains
    assert title[0].strict_rank == 1  # S2 title-equivalent same work
    assert summarize(title)["strict_at_20"] == 1.0
