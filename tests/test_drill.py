from unittest.mock import patch

import httpx

from atlas.retrieval.drill import drill
from atlas.retrieval.search import Candidate, s2_paper_id


def make_candidate(paper_id: str, source: str = "s2") -> Candidate:
    return Candidate(paper_id=paper_id, title="t", abstract="a", published=None, source=source)


def test_drill_expands_via_references_and_citations():
    seed = [make_candidate("p1")]
    with (
        patch("atlas.retrieval.drill.get_references", return_value=[make_candidate("ref1")]),
        patch("atlas.retrieval.drill.get_citations", return_value=[make_candidate("cite1")]),
    ):
        result = drill(seed)
    assert {c.paper_id for c in result.candidates} == {"ref1", "cite1"}
    assert (result.n_ok, result.n_failed) == (2, 0)


def test_drill_deduplicates_against_seed_set():
    seed = [make_candidate("p1"), make_candidate("p2")]
    with (
        patch("atlas.retrieval.drill.get_references", return_value=[make_candidate("p2")]),
        patch("atlas.retrieval.drill.get_citations", return_value=[]),
    ):
        result = drill(seed)
    assert result.candidates == []  # p2 was already a seed


def test_drill_deduplicates_across_multiple_seeds():
    seed = [make_candidate("p1"), make_candidate("p2")]
    with (
        patch("atlas.retrieval.drill.get_references", return_value=[make_candidate("shared")]),
        patch("atlas.retrieval.drill.get_citations", return_value=[]),
    ):
        result = drill(seed)
    assert [c.paper_id for c in result.candidates] == ["shared"]  # only added once, not twice


def test_drill_in_degree_counts_multiplicity_across_seeds():
    """'shared' is deduplicated in `candidates` (added once), but in_degree
    must still record that both seeds' reference lists surfaced it — that
    multiplicity is the in-pool citation-count signal Stage 1 ranks on."""
    seed = [make_candidate("p1"), make_candidate("p2")]
    with (
        patch("atlas.retrieval.drill.get_references", return_value=[make_candidate("shared")]),
        patch("atlas.retrieval.drill.get_citations", return_value=[]),
    ):
        result = drill(seed)
    assert result.in_degree == {"shared": 2}


def test_drill_in_degree_empty_when_no_edges():
    seed = [make_candidate("p1")]
    with (
        patch("atlas.retrieval.drill.get_references", return_value=[]),
        patch("atlas.retrieval.drill.get_citations", return_value=[]),
    ):
        result = drill(seed)
    assert result.in_degree == {}


def test_drill_formats_arxiv_ids_for_s2():
    """The 404 mirror-bug: a bare versioned arXiv id must be sent to S2 as
    `arXiv:<id>` (version stripped) or the citation lookup silently 404s."""
    seed = [make_candidate("2106.09685v1", source="arxiv")]
    seen_ids = []

    def capture(pid, client=None):
        seen_ids.append(pid)
        return []

    with (
        patch("atlas.retrieval.drill.get_references", side_effect=capture),
        patch("atlas.retrieval.drill.get_citations", side_effect=capture),
    ):
        drill(seed)
    assert seen_ids == ["arXiv:2106.09685", "arXiv:2106.09685"]


def test_drill_counts_failures_separately_from_empties():
    """A throttled/404 hop is counted in n_failed, not silently swallowed as
    'no references found', and must not abort the rest of the expansion."""
    seed = [make_candidate("p1")]

    def boom(pid, client=None):
        raise httpx.HTTPStatusError("429", request=None, response=None)

    with (
        patch("atlas.retrieval.drill.get_references", side_effect=boom),
        patch("atlas.retrieval.drill.get_citations", return_value=[make_candidate("cite1")]),
    ):
        result = drill(seed, provider="s2")
    assert [c.paper_id for c in result.candidates] == ["cite1"]  # citations still collected
    assert result.n_failed == 1
    assert result.n_ok == 1


def test_drill_can_fallback_to_openalex_when_s2_edge_fails():
    seed = [make_candidate("p1")]

    def boom(pid, client=None):
        raise httpx.HTTPStatusError("429", request=None, response=None)

    with (
        patch("atlas.retrieval.drill.get_references", side_effect=boom),
        patch("atlas.retrieval.drill.get_openalex_references", return_value=[make_candidate("oa-ref", "openalex")]),
        patch("atlas.retrieval.drill.get_citations", return_value=[]),
    ):
        result = drill(seed, provider="s2_openalex")
    assert [c.paper_id for c in result.candidates] == ["oa-ref"]
    assert result.n_ok == 2
    assert result.n_failed == 0


def test_s2_paper_id_passthrough_for_native_ids():
    assert s2_paper_id(make_candidate("abc123sha", source="s2")) == "abc123sha"
    assert s2_paper_id(make_candidate("2312.00752v2", source="arxiv")) == "arXiv:2312.00752"
