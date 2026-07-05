from unittest.mock import patch

import numpy as np

from atlas.retrieval.loop import LoopConfig, run_loop
from atlas.retrieval.search import Candidate

ATOM = "flow matching for latent rollouts"


def make_candidate(paper_id: str, abstract: str) -> Candidate:
    return Candidate(paper_id=paper_id, title=paper_id, abstract=abstract, published=None, source="arxiv")


def _fake_embed(texts: list[str]):
    """ATOM and any 'NEAR' text embed to [1,0]; everything else to [0,1]."""
    vecs = []
    for t in texts:
        if t == ATOM or "NEAR" in t:
            vecs.append([1.0, 0.0])
        else:
            vecs.append([0.0, 1.0])
    return np.array(vecs)


def _fake_cluster(embeddings, min_cluster_size=2):
    """Deterministic: label by which axis dominates, matching _fake_embed's split."""
    return np.array([0 if row[0] > row[1] else 1 for row in embeddings])


def _patched():
    return (
        patch("atlas.retrieval.loop.embed_texts", side_effect=_fake_embed),
        patch("atlas.retrieval.loop.cluster_embeddings", side_effect=_fake_cluster),
    )


def test_loop_saturates_when_no_new_candidates_on_second_round():
    seed = [make_candidate("p1", "NEAR abstract")]
    calls = {"n": 0}

    def search_fn(q):
        calls["n"] += 1
        return seed if calls["n"] == 1 else []

    def drill_fn(near):
        return []  # drill adds nothing new -> saturation this same round

    p_embed, p_cluster = _patched()
    with p_embed, p_cluster:
        result = run_loop(ATOM, ["query"], search_fn, drill_fn, LoopConfig(max_iterations=4))

    assert result.stop_reason == "SATURATION"
    assert {c.paper_id for c in result.candidates} == {"p1"}


def test_loop_hits_budget_cap():
    many = [make_candidate(f"p{i}", "NEAR abstract") for i in range(10)]

    def search_fn(q):
        return many

    def drill_fn(near):
        return []

    p_embed, p_cluster = _patched()
    with p_embed, p_cluster:
        result = run_loop(
            ATOM, ["query"], search_fn, drill_fn, LoopConfig(max_iterations=4, max_papers=5)
        )

    assert result.stop_reason == "BUDGET"
    assert len(result.candidates) == 5


def test_loop_triage_excludes_far_clusters_from_drill():
    near_paper = make_candidate("near1", "NEAR abstract")
    far_paper = make_candidate("far1", "FAR abstract")
    drilled_ids = []

    def search_fn(q):
        return [near_paper, far_paper]

    def drill_fn(near):
        drilled_ids.extend(c.paper_id for c in near)
        return []

    p_embed, p_cluster = _patched()
    with p_embed, p_cluster:
        run_loop(ATOM, ["query"], search_fn, drill_fn, LoopConfig(max_iterations=2))

    assert drilled_ids == ["near1"]  # far cluster never reached the drill step


def test_loop_continues_across_iterations_via_drill_additions():
    round_papers = {
        1: [make_candidate("p1", "NEAR abstract")],
    }
    drill_calls = {"n": 0}

    def search_fn(q):
        return round_papers.get(1, []) if drill_calls["n"] == 0 else []

    def drill_fn(near):
        drill_calls["n"] += 1
        if drill_calls["n"] == 1:
            return [make_candidate("p2", "NEAR abstract from drill")]
        return []

    p_embed, p_cluster = _patched()
    with p_embed, p_cluster:
        result = run_loop(ATOM, ["query"], search_fn, drill_fn, LoopConfig(max_iterations=4))

    assert "p2" in {c.paper_id for c in result.candidates}
    assert result.stop_reason == "SATURATION"
    assert result.iterations_run >= 2
