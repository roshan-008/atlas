"""Stage 1 retention-sweep logic — offline. Under test: the ranking + retention
bookkeeping, not SPECTER itself (embed is mocked)."""

import numpy as np

from atlas.retrieval.search import Candidate

from bench.stage1_filter import CUTOFFS, PoolResult, _rank_by_similarity, summarize


def _fake_embed(vectors: dict[str, list[float]]):
    def embed(texts):
        rows = []
        for t in texts:
            v = np.array(vectors[t], dtype=float)
            n = np.linalg.norm(v)
            rows.append(v / n if n else v)
        return np.vstack(rows)
    return embed


def test_rank_by_similarity_orders_descending():
    c1 = Candidate("1", "far", "off topic", None, "arxiv")
    c2 = Candidate("2", "near", "on topic", None, "arxiv")
    embed = _fake_embed({
        "idea": [1, 0],
        "far. off topic": [0, 1],
        "near. on topic": [0.9, 0.1],
    })
    ranked = _rank_by_similarity("idea", [c1, c2], {}, embed=embed)
    assert [c.paper_id for c in ranked] == ["2", "1"]


def test_rank_by_similarity_empty_pool():
    assert _rank_by_similarity("idea", [], {}, embed=_fake_embed({"idea": [1, 0]})) == []


def test_rank_by_similarity_in_degree_floor_overrides_cosine():
    # "1" is lexically near but cited by nobody in-pool; "2" is lexically far
    # (the old-seminal-paper case) but cited by 3 pool members -> floor wins.
    c1 = Candidate("1", "near", "on topic", None, "arxiv")
    c2 = Candidate("2", "far", "off topic", None, "arxiv")
    embed = _fake_embed({
        "idea": [1, 0],
        "near. on topic": [0.9, 0.1],
        "far. off topic": [0, 1],
    })
    ranked = _rank_by_similarity("idea", [c1, c2], {"2": 3}, embed=embed, floor=3)
    assert [c.paper_id for c in ranked] == ["2", "1"]


def test_rank_by_similarity_interleaves_old_low_degree_candidates():
    # GCN/Dropout-like failure: the old source is lexically far and only has
    # in_degree=1, so a hard floor alone would not rescue it. The v2 ranker
    # keeps a route for older citation-neighborhood candidates.
    near = Candidate("near", "near", "on topic", "2024-01-01", "arxiv")
    graph = Candidate("graph", "graph", "weak", "2020-01-01", "arxiv")
    old = Candidate("old", "old", "lexical drift", "1991-01-01", "arxiv")
    embed = _fake_embed({
        "idea": [1, 0],
        "near. on topic": [0.99, 0.01],
        "graph. weak": [0.4, 0.6],
        "old. lexical drift": [0, 1],
    })
    ranked = _rank_by_similarity("idea", [near, graph, old], {"old": 1}, embed=embed, floor=2)
    assert [c.paper_id for c in ranked[:3]] == ["near", "old", "graph"]


def test_summarize_retention_curve_and_chosen_cut():
    # 2 concepts have the strict target; one at rank 3, one at rank 40.
    results = [
        PoolResult("a", pool_size=100, has_strict_target=True, strict_rank=3,
                   has_any_target=True, any_rank=3),
        PoolResult("b", pool_size=100, has_strict_target=True, strict_rank=40,
                   has_any_target=True, any_rank=40),
        PoolResult("c", pool_size=100, has_strict_target=False, strict_rank=None,
                   has_any_target=False, any_rank=None),
    ]
    s = summarize(results)
    assert s["n_has_strict_target"] == 2
    # at N=5 only rank-3 concept retained -> 1/2 = 0.5
    assert s["retention_strict"][5] == 0.5
    # at N=50 both retained -> 1.0
    assert s["retention_strict"][50] == 1.0
    # chosen cut is the smallest N clearing 0.95 -> 50
    assert s["chosen_cut_strict"] == 50


def test_summarize_no_cutoff_clears_bar():
    results = [
        PoolResult("a", pool_size=200, has_strict_target=True, strict_rank=150,
                   has_any_target=True, any_rank=150),
    ]
    s = summarize(results)
    assert s["chosen_cut_strict"] is None
    assert all(v == 0.0 for v in s["retention_strict"].values())
