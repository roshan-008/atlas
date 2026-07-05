from datetime import date

import httpx
import respx

from atlas.retrieval.recent import (
    discover_recent_papers,
    is_query_relevant,
    parse_published_date,
    rank_recent_papers,
    render_recent_report,
)
from atlas.retrieval.search import ARXIV_API, CROSSREF_API, OPENALEX_API, Candidate
from atlas.retrieval.recent import RecentReport

_EMPTY_FEED = '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'


def test_parse_published_date_accepts_common_provider_formats():
    assert parse_published_date("2026-07-04T12:00:00Z") == date(2026, 7, 4)
    assert parse_published_date("2026-07") == date(2026, 7, 1)
    assert parse_published_date("2026") == date(2026, 1, 1)
    assert parse_published_date(None) is None


def test_recent_ranking_prefers_fresh_identifier_rich_papers():
    older = Candidate(
        paper_id="old",
        title="Older Paper",
        abstract="abstract",
        published="2026-06-01",
        source="crossref",
        doi="10.0000/old",
    )
    fresh = Candidate(
        paper_id="2607.00001v1",
        title="Fresh Paper",
        abstract="abstract",
        published="2026-07-04T00:00:00Z",
        source="arxiv",
    )

    ranked = rank_recent_papers(
        [older, fresh],
        since=date(2026, 6, 5),
        until=date(2026, 7, 5),
        top_k=2,
    )

    assert ranked[0].candidate.title == "Fresh Paper"
    assert ranked[0].rank == 1
    assert "arXiv-linked" in ranked[0].reasons


def test_recent_query_relevance_rejects_loose_generation_matches():
    loose = Candidate(
        paper_id="loose",
        title="A new image generation benchmark",
        abstract="Fresh but about visual synthesis and world simulation.",
        published="2026-07-04",
        source="arxiv",
    )
    relevant = Candidate(
        paper_id="rag",
        title="Retrieval-Augmented Generation for Scientific Review",
        abstract="RAG for grounded literature search.",
        published="2026-07-01",
        source="openalex",
    )

    assert not is_query_relevant(loose, "retrieval augmented generation")
    assert is_query_relevant(relevant, "retrieval augmented generation")


@respx.mock
def test_discover_recent_pushes_window_to_every_provider():
    # The window floor must reach the providers server-side, not just filter
    # client-side — otherwise a wide window returns only the newest handful.
    arxiv = respx.get(ARXIV_API).mock(
        return_value=httpx.Response(200, text=_EMPTY_FEED)
    )
    openalex = respx.get(f"{OPENALEX_API}/works").mock(
        return_value=httpx.Response(200, json={"results": []})
    )
    crossref = respx.get(f"{CROSSREF_API}/works").mock(
        return_value=httpx.Response(200, json={"message": {"items": []}})
    )

    report = discover_recent_papers(
        "retrieval augmented generation",
        days=365,
        until=date(2026, 7, 4),
    )

    assert (
        "submittedDate:[202507040000 TO 202607040000]"
        in arxiv.calls[0].request.url.params["search_query"]
    )
    assert openalex.calls[0].request.url.params["filter"] == (
        "from_publication_date:2025-07-04,to_publication_date:2026-07-04"
    )
    assert crossref.calls[0].request.url.params["filter"] == (
        "from-pub-date:2025-07-04,until-pub-date:2026-07-04"
    )
    # every provider answered; report is well-formed even with empty pools
    assert {r.provider for r in report.provider_receipts} == {
        "arxiv",
        "openalex",
        "crossref",
    }
    assert report.pool_size == 0


def test_recent_report_mentions_frontier_not_prior_art():
    paper = Candidate("p1", "Fresh Result", "abstract", "2026-07-04", "openalex")
    ranked = rank_recent_papers(
        [paper],
        since=date(2026, 6, 5),
        until=date(2026, 7, 5),
        top_k=1,
    )
    report = RecentReport(
        query="retrieval augmented generation",
        since="2026-06-05",
        until="2026-07-05",
        window_days=30,
        pool_size=1,
        returned=1,
        provider_receipts=(),
        papers=tuple(ranked),
    )

    rendered = render_recent_report(report)

    assert "Recent literature report" in rendered
    assert "Fresh papers" in rendered
