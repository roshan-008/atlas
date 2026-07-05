import numpy as np

from atlas.retrieval.drill import DrillResult
from atlas.retrieval.search import Candidate
from atlas.retrieval.snowball import snowball


def _cand(pid: str, *, source="arxiv", published=None, arxiv_id=None) -> Candidate:
    return Candidate(
        paper_id=pid, title=f"paper {pid}", abstract="alpha",
        published=published, source=source, arxiv_id=arxiv_id,
    )


def _flat_embed(texts):
    return np.ones((len(texts), 2)) / np.sqrt(2)


def test_snowball_merges_neighborhood_and_counts_degree():
    seed = _cand("2005.11401v1")
    neighbor = _cand("s2sha", source="s2", arxiv_id="1701.06538")

    def fake_drill(seeds, *, client=None, provider="s2_openalex"):
        return DrillResult(
            candidates=[neighbor],
            in_degree={"1701.06538": 2},
            n_ok=2, n_failed=0,
        )

    result = snowball("proposal", [seed], embed=_flat_embed, drill_fn=fake_drill)
    keys = {c.paper_id for c in result.pool}
    assert keys == {"2005.11401v1", "s2sha"}
    assert result.in_degree.get("arxiv:1701.06538") == 2
    assert result.n_added == 1
    assert result.rounds_run == 1


def test_snowball_dedupes_same_paper_across_providers():
    seed = _cand("2005.11401v1")
    dup = _cand("W9", source="openalex", arxiv_id="2005.11401")

    def fake_drill(seeds, *, client=None, provider="s2_openalex"):
        return DrillResult(candidates=[dup], in_degree={}, n_ok=1, n_failed=0)

    result = snowball("proposal", [seed], embed=_flat_embed, drill_fn=fake_drill)
    assert len(result.pool) == 1
    assert result.n_added == 0


def test_snowball_date_caps_expansion():
    seed = _cand("1512.03385v1", published="2015-12-10")
    future = _cand("2401.00001v1", published="2024-01-01")

    def fake_drill(seeds, *, client=None, provider="s2_openalex"):
        return DrillResult(candidates=[future], in_degree={}, n_ok=1, n_failed=0)

    result = snowball(
        "proposal", [seed], embed=_flat_embed, drill_fn=fake_drill,
        before="2016-01-01",
    )
    assert [c.paper_id for c in result.pool] == ["1512.03385v1"]


def test_snowball_stops_when_no_new_candidates():
    seed = _cand("2005.11401v1")
    calls = []

    def fake_drill(seeds, *, client=None, provider="s2_openalex"):
        calls.append([s.paper_id for s in seeds])
        return DrillResult(candidates=[], in_degree={}, n_ok=1, n_failed=0)

    result = snowball(
        "proposal", [seed], rounds=3, embed=_flat_embed, drill_fn=fake_drill,
    )
    assert result.rounds_run == 1  # nothing added -> stop, do not burn rounds
    assert len(calls) == 1


def test_snowball_does_not_redrill_same_seed():
    seed = _cand("2005.11401v1")
    extra = _cand("1701.06538v1")
    drilled: list[list[str]] = []

    def fake_drill(seeds, *, client=None, provider="s2_openalex"):
        drilled.append([s.paper_id for s in seeds])
        return DrillResult(candidates=[extra], in_degree={}, n_ok=1, n_failed=0)

    snowball(
        "proposal", [seed], rounds=2, top_m=1, embed=_flat_embed,
        drill_fn=fake_drill,
    )
    flat = [pid for round_seeds in drilled for pid in round_seeds]
    assert len(flat) == len(set(flat))  # every drilled seed distinct
