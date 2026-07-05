from datetime import date

from atlas.retrieval.recent import (
    is_query_relevant,
    parse_published_date,
    rank_recent_papers,
    render_recent_report,
)
from atlas.retrieval.search import Candidate
from atlas.retrieval.recent import RecentReport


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
