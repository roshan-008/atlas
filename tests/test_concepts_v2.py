import re

from bench.concepts_v2 import (
    EXTENSION,
    GROUND_TRUTH_V2,
    cell_counts,
    dev_concepts,
    holdout_concepts,
    split_of,
)
from bench.stage1_publishable import CaseScore, cell_breakdown

_ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}$")


def test_no_duplicate_idea_ids():
    ids = [c.idea_id for c in GROUND_TRUTH_V2]
    assert len(ids) == len(set(ids))


def test_extension_ids_are_wellformed_and_tagged():
    for concept in EXTENSION:
        assert concept.pub_year >= 2013, concept.idea_id
        assert concept.canonical, concept.idea_id
        for arxiv_id in concept.key_arxiv_ids:
            assert _ARXIV_ID.match(arxiv_id), (concept.idea_id, arxiv_id)


def test_atom_texts_avoid_their_own_canonical_names():
    # The benchmark's premise: proposals paraphrase, so the atom must not just
    # contain its multiword canonical name verbatim.
    for concept in EXTENSION:
        atom = concept.atom_text.lower()
        for name in concept.canonical:
            if len(name.split()) >= 2:
                assert name.lower() not in atom, (concept.idea_id, name)


def test_split_is_deterministic_and_covers_both_sides():
    assert split_of("moe") == split_of("moe")
    dev = dev_concepts()
    holdout = holdout_concepts()
    assert len(dev) + len(holdout) == len(GROUND_TRUTH_V2)
    assert dev and holdout
    assert {c.idea_id for c in dev}.isdisjoint({c.idea_id for c in holdout})


def test_every_cell_has_concepts_in_both_splits():
    for cell, counts in cell_counts().items():
        assert counts["dev"] >= 1, cell
        assert counts["holdout"] >= 1, cell


def test_cell_breakdown_summarizes_per_cell():
    scores = [
        CaseScore("a", "old/coined", 100, strict_rank=3, any_rank=3,
                  metric="m"),
        CaseScore("b", "old/coined", 100, strict_rank=50, any_rank=10,
                  metric="m"),
        CaseScore("c", "recent/coined", 100, strict_rank=None, any_rank=None,
                  metric="m"),
    ]
    rows = {row["cell"]: row for row in cell_breakdown(scores)}
    assert rows["old/coined"]["strict_at_cutoff"] == 0.5
    assert rows["old/coined"]["any_at_cutoff"] == 1.0
    assert rows["recent/coined"]["strict_at_cutoff"] is None
    assert rows["recent/coined"]["pool_miss_ids"] == ["c"]
