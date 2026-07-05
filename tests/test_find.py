from unittest.mock import patch

from atlas.retrieval.find import find_prior_art
from atlas.retrieval.fuse import FusedCandidate
from atlas.retrieval.ground import GroundedLadder
from atlas.retrieval.ladder import ConceptLadder
from atlas.retrieval.search import Candidate
from atlas.retrieval.snowball import SnowballResult


def _cand(pid: str, published="2020-01-01") -> Candidate:
    return Candidate(
        paper_id=pid, title=f"paper {pid}", abstract="alpha",
        published=published, source="arxiv",
    )


class RecordingRetriever:
    name = "recording"

    def __init__(self, results):
        self.results = results
        self.calls: list[dict] = []

    def search(self, query, *, max_results=20, client=None, before=None):
        self.calls.append({"query": query, "before": before})
        return list(self.results)


def _grounded(ladder: ConceptLadder) -> GroundedLadder:
    return GroundedLadder(ladder=ladder, mined_names=["mamba"], cue_titles=[], n_cue_queries=2)


def _fused(pool):
    return [
        FusedCandidate(candidate=c, rank=i, score=1.0 - i * 0.1, similarity=0.5,
                       rrf=0.0, in_degree=0, cited_by=0)
        for i, c in enumerate(pool, 1)
    ]


def test_find_prior_art_wires_ground_snowball_and_fusion(tmp_path):
    pool = [_cand("2312.00752v1"), _cand("2111.00396v1")]
    retriever = RecordingRetriever(pool)
    ladder = ConceptLadder(canonical_names=["state space model"], aliases=["mamba"])

    with (
        patch("atlas.retrieval.find.grounded_ladder", return_value=_grounded(ladder)),
        patch(
            "atlas.retrieval.find.snowball",
            return_value=SnowballResult(
                pool=pool, in_degree={}, rounds_run=1, n_added=3, n_ok=2, n_failed=1
            ),
        ) as mock_snowball,
        patch(
            "atlas.retrieval.find.fuse_rank", side_effect=lambda *a, **k: _fused(pool)
        ) as mock_fuse,
    ):
        report = find_prior_art(
            "descr", tmp_path, before="2024-01-01", retrievers=(retriever,), top_k=1
        )

    assert report.queries == ("state space model", "mamba")
    assert all(call["before"] == "2024-01-01" for call in retriever.calls)
    assert report.mined_names == ("mamba",)
    assert report.snowball_added == 3
    assert report.drill_failures == 1
    assert report.pool_size == 2
    assert len(report.results) == 1
    assert mock_snowball.call_args.kwargs["before"] == "2024-01-01"
    # fusion received consensus rankings from the keyword sweep
    assert mock_fuse.call_args.kwargs["query_rankings"]


def test_find_prior_art_date_caps_provider_results(tmp_path):
    stale = _cand("2401.99999v1", published="2024-06-01")
    ok = _cand("2005.11401v1", published="2020-05-22")
    retriever = RecordingRetriever([stale, ok])
    ladder = ConceptLadder(canonical_names=["rag"])

    captured: dict = {}

    def fake_snowball(description, pool, **kwargs):
        captured["pool"] = list(pool)
        return SnowballResult(
            pool=list(pool), in_degree={}, rounds_run=0, n_added=0, n_ok=0, n_failed=0
        )

    with (
        patch("atlas.retrieval.find.grounded_ladder", return_value=_grounded(ladder)),
        patch("atlas.retrieval.find.snowball", side_effect=fake_snowball),
        patch("atlas.retrieval.find.fuse_rank", side_effect=lambda *a, **k: []),
    ):
        find_prior_art("descr", tmp_path, before="2024-01-01", retrievers=(retriever,))

    assert [c.paper_id for c in captured["pool"]] == ["2005.11401v1"]


def test_find_prior_art_cold_ladder_when_grounding_disabled(tmp_path):
    retriever = RecordingRetriever([_cand("1512.03385v1")])
    ladder = ConceptLadder(canonical_names=["residual network"])

    with (
        patch("atlas.retrieval.find.build_ladder", return_value=ladder) as mock_cold,
        patch(
            "atlas.retrieval.find.snowball",
            return_value=SnowballResult(
                pool=[], in_degree={}, rounds_run=0, n_added=0, n_ok=0, n_failed=0
            ),
        ),
        patch("atlas.retrieval.find.fuse_rank", side_effect=lambda *a, **k: []),
    ):
        report = find_prior_art("descr", tmp_path, retrievers=(retriever,), grounded=False)

    mock_cold.assert_called_once()
    assert report.mined_names == ()
