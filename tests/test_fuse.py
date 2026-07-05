import numpy as np
import pytest

from atlas.retrieval.fuse import FuseWeights, fuse_rank, rrf_scores
from atlas.retrieval.search import Candidate


def _cand(pid: str, *, published=None, cited=None) -> Candidate:
    return Candidate(
        paper_id=pid, title=f"paper {pid}", abstract="alpha beta",
        published=published, source="arxiv", cited_by_count=cited,
    )


def _embed_factory(similarities: list[float]):
    """Fake embed: proposal is [1,0,...]; candidate i gets cosine sims[i]."""

    def embed(texts: list[str]) -> np.ndarray:
        n = len(texts) - 1
        out = np.zeros((n + 1, 2), dtype=float)
        out[0] = [1.0, 0.0]
        for i, sim in enumerate(similarities[:n], 1):
            out[i] = [sim, np.sqrt(max(1.0 - sim * sim, 0.0))]
        return out

    return embed


def test_rrf_accumulates_consensus_across_rankings():
    scores = rrf_scores([["a", "b"], ["a", "c"]], k=0)
    assert scores["a"] == pytest.approx(2.0)  # rank 1 twice
    assert scores["b"] == pytest.approx(0.5)
    assert scores["c"] == pytest.approx(0.5)


def test_fuse_rank_orders_by_similarity_when_other_signals_absent():
    pool = [_cand("p1"), _cand("p2"), _cand("p3")]
    ranked = fuse_rank(
        "proposal", pool, embed=_embed_factory([0.2, 0.9, 0.5]),
        key_fn=lambda c: c.paper_id,
    )
    assert [r.candidate.paper_id for r in ranked] == ["p2", "p3", "p1"]
    assert ranked[0].rank == 1


def test_fuse_rank_floor_boost_rescues_graph_qualified_node():
    # A seminal with middling similarity (lexical drift) but strong graph
    # lineage must beat a similarity-flattering lookalike.
    pool = [_cand("seminal"), _cand("lookalike"), _cand("junk")]
    ranked = fuse_rank(
        "proposal", pool,
        in_degree={"seminal": 5, "lookalike": 0, "junk": 0},
        embed=_embed_factory([0.5, 0.9, 0.1]),
        key_fn=lambda c: c.paper_id,
    )
    assert ranked[0].candidate.paper_id == "seminal"
    assert ranked[0].in_degree == 5


def test_fuse_rank_floor_boost_gated_against_offdomain_poisoning():
    # An off-domain paper with high in-degree (dense junk neighborhood) must
    # NOT be promoted above genuinely similar candidates: the boost is gated
    # on above-median similarity.
    pool = [_cand("junk_classic"), _cand("on_topic"), _cand("also_on_topic")]
    ranked = fuse_rank(
        "proposal", pool,
        in_degree={"junk_classic": 4, "on_topic": 0, "also_on_topic": 0},
        embed=_embed_factory([0.1, 0.9, 0.8]),
        key_fn=lambda c: c.paper_id,
    )
    assert ranked[0].candidate.paper_id == "on_topic"
    assert ranked[-1].candidate.paper_id == "junk_classic"


def test_fuse_rank_query_consensus_breaks_similarity_ties():
    pool = [_cand("a"), _cand("b")]
    ranked = fuse_rank(
        "proposal", pool,
        query_rankings=[["b"], ["b"], ["a"]],
        embed=_embed_factory([0.5, 0.5]),
        key_fn=lambda c: c.paper_id,
    )
    assert ranked[0].candidate.paper_id == "b"
    assert ranked[0].rrf > ranked[1].rrf


def test_fuse_rank_age_prior_prefers_older_on_otherwise_equal_signals():
    pool = [_cand("new", published="2024-01-01"), _cand("old", published="2014-01-01")]
    ranked = fuse_rank(
        "proposal", pool, embed=_embed_factory([0.5, 0.5]),
        key_fn=lambda c: c.paper_id,
        weights=FuseWeights(similarity=0.0, rrf=0.0, graph=0.0, citation=0.0, age=1.0),
    )
    assert ranked[0].candidate.paper_id == "old"


def test_fuse_rank_citation_signal_used_when_present():
    pool = [_cand("famous", cited=50000), _cand("obscure", cited=3)]
    ranked = fuse_rank(
        "proposal", pool, embed=_embed_factory([0.5, 0.5]),
        key_fn=lambda c: c.paper_id,
        weights=FuseWeights(similarity=0.0, rrf=0.0, graph=0.0, citation=1.0, age=0.0),
    )
    assert ranked[0].candidate.paper_id == "famous"
    assert ranked[0].cited_by == 50000


def test_fuse_rank_rejects_bad_embedding_shape():
    def bad_embed(texts):
        return np.zeros((1, 2))

    with pytest.raises(ValueError):
        fuse_rank("p", [_cand("x")], embed=bad_embed)


def test_fuse_rank_empty_pool():
    assert fuse_rank("p", []) == []
