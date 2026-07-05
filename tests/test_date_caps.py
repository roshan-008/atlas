"""Server-side date-cap parameters: every provider pushes `before` into the
query so originals are not crowded out by post-cutoff follow-ups."""

import httpx
import respx

from atlas.retrieval.providers import FunctionRetriever
from atlas.retrieval.search import (
    ARXIV_API,
    CROSSREF_API,
    OPENALEX_API,
    S2_API,
    search_arxiv,
    search_crossref,
    search_openalex,
    search_semantic_scholar,
)

_EMPTY_FEED = '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'


@respx.mock
def test_arxiv_before_becomes_submitted_date_clause():
    route = respx.get(ARXIV_API).mock(
        return_value=httpx.Response(200, text=_EMPTY_FEED)
    )
    search_arxiv("neural radiance field", before="2020-03-19")
    query = route.calls[0].request.url.params["search_query"]
    assert "submittedDate:[190001010000 TO 202003190000]" in query
    assert "all:neural radiance field" in query


@respx.mock
def test_arxiv_no_cap_without_before():
    route = respx.get(ARXIV_API).mock(
        return_value=httpx.Response(200, text=_EMPTY_FEED)
    )
    search_arxiv("nerf")
    assert "submittedDate" not in route.calls[0].request.url.params["search_query"]


@respx.mock
def test_openalex_before_becomes_to_publication_date_filter():
    route = respx.get(f"{OPENALEX_API}/works").mock(
        return_value=httpx.Response(200, json={"results": []})
    )
    search_openalex("nerf", before="2020-03-19")
    assert route.calls[0].request.url.params["filter"] == "to_publication_date:2020-03-19"


@respx.mock
def test_crossref_before_becomes_until_pub_date_filter():
    route = respx.get(f"{CROSSREF_API}/works").mock(
        return_value=httpx.Response(200, json={"message": {"items": []}})
    )
    search_crossref("nerf", before="2020-03-19")
    assert route.calls[0].request.url.params["filter"] == "until-pub-date:2020-03-19"


@respx.mock
def test_s2_before_becomes_open_start_date_range():
    route = respx.get(f"{S2_API}/paper/search").mock(
        return_value=httpx.Response(200, json={"data": []})
    )
    search_semantic_scholar("nerf", before="2020-03-19")
    assert route.calls[0].request.url.params["publicationDateOrYear"] == ":2020-03-19"


@respx.mock
def test_s2_search_carries_external_ids():
    respx.get(f"{S2_API}/paper/search").mock(
        return_value=httpx.Response(
            200,
            json={"data": [{
                "paperId": "sha1", "title": "T", "abstract": "A",
                "publicationDate": "2020-01-01",
                "externalIds": {"ArXiv": "2005.11401", "DOI": "10.1/x"},
            }]},
        )
    )
    [candidate] = search_semantic_scholar("rag")
    assert candidate.arxiv_id == "2005.11401"
    assert candidate.doi == "10.1/x"


@respx.mock
def test_arxiv_since_and_before_bound_the_submitted_date_window():
    route = respx.get(ARXIV_API).mock(
        return_value=httpx.Response(200, text=_EMPTY_FEED)
    )
    search_arxiv("rag", since="2025-07-04", before="2026-07-04")
    query = route.calls[0].request.url.params["search_query"]
    assert "submittedDate:[202507040000 TO 202607040000]" in query


@respx.mock
def test_openalex_since_becomes_from_publication_date_filter():
    route = respx.get(f"{OPENALEX_API}/works").mock(
        return_value=httpx.Response(200, json={"results": []})
    )
    search_openalex("rag", since="2025-07-04", before="2026-07-04")
    assert route.calls[0].request.url.params["filter"] == (
        "from_publication_date:2025-07-04,to_publication_date:2026-07-04"
    )


@respx.mock
def test_crossref_since_becomes_from_pub_date_filter():
    route = respx.get(f"{CROSSREF_API}/works").mock(
        return_value=httpx.Response(200, json={"message": {"items": []}})
    )
    search_crossref("rag", since="2025-07-04", before="2026-07-04")
    assert route.calls[0].request.url.params["filter"] == (
        "from-pub-date:2025-07-04,until-pub-date:2026-07-04"
    )


@respx.mock
def test_s2_since_and_before_become_closed_date_range():
    route = respx.get(f"{S2_API}/paper/search").mock(
        return_value=httpx.Response(200, json={"data": []})
    )
    search_semantic_scholar("rag", since="2025-07-04", before="2026-07-04")
    assert route.calls[0].request.url.params["publicationDateOrYear"] == (
        "2025-07-04:2026-07-04"
    )


def test_function_retriever_forwards_before_only_when_supported():
    seen: dict = {}

    def with_before(query, *, max_results=20, client=None, before=None):
        seen["with"] = before
        return []

    def without_before(query, *, max_results=20, client=None):
        seen["without"] = True
        return []

    FunctionRetriever("a", with_before).search("q", before="2020-01-01")
    assert seen["with"] == "2020-01-01"
    # must not raise for a legacy search function without `before`
    FunctionRetriever("b", without_before).search("q", before="2020-01-01")
    assert seen["without"]
