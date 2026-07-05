import httpx
import respx

from atlas.retrieval.search import (
    ARXIV_API,
    CROSSREF_API,
    OPENALEX_API,
    S2_API,
    date_cap,
    get_citations,
    get_openalex_citations,
    get_openalex_references,
    get_references,
    search_arxiv,
    search_crossref,
    search_openalex,
    search_semantic_scholar,
)

_ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v1</id>
    <title>Flow Matching for Latent World Models</title>
    <summary>We propose flow matching for latent rollouts.</summary>
    <published>2024-01-15T00:00:00Z</published>
  </entry>
</feed>"""


@respx.mock
def test_search_arxiv_parses_atom_feed():
    respx.get(ARXIV_API).mock(return_value=httpx.Response(200, text=_ARXIV_FEED))
    results = search_arxiv("flow matching")
    assert len(results) == 1
    assert results[0].paper_id == "2401.12345v1"
    assert results[0].title == "Flow Matching for Latent World Models"
    assert results[0].source == "arxiv"


@respx.mock
def test_search_semantic_scholar_parses_json():
    respx.get(f"{S2_API}/paper/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "paperId": "abc123",
                        "title": "Rectified Flow",
                        "abstract": "A generative model.",
                        "publicationDate": "2024-03-01",
                    }
                ]
            },
        )
    )
    results = search_semantic_scholar("rectified flow")
    assert len(results) == 1
    assert results[0].paper_id == "abc123"
    assert results[0].source == "s2"


@respx.mock
def test_search_openalex_parses_work_and_abstract():
    respx.get(f"{OPENALEX_API}/works").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W123",
                        "doi": "https://doi.org/10.48550/arXiv.2401.12345",
                        "title": "World Models",
                        "publication_date": "2024-01-01",
                        "ids": {"openalex": "https://openalex.org/W123"},
                        "abstract_inverted_index": {"hello": [0], "world": [1]},
                    }
                ]
            },
        )
    )

    results = search_openalex("world models")

    assert results[0].source == "openalex"
    assert results[0].openalex_id == "https://openalex.org/W123"
    assert results[0].arxiv_id == "2401.12345"
    assert results[0].abstract == "hello world"


@respx.mock
def test_search_crossref_parses_doi_metadata():
    respx.get(f"{CROSSREF_API}/works").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": "10.48550/arXiv.2401.12345",
                            "title": ["World Models"],
                            "abstract": "<jats:p>hello</jats:p>",
                            "published-online": {"date-parts": [[2024, 1, 2]]},
                        }
                    ]
                }
            },
        )
    )

    results = search_crossref("world models")

    assert results[0].source == "crossref"
    assert results[0].arxiv_id == "2401.12345"
    assert results[0].published == "2024-01-02"


@respx.mock
def test_get_references_parses_cited_paper():
    respx.get(f"{S2_API}/paper/abc123/references").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "citedPaper": {
                            "paperId": "ref1",
                            "title": "An earlier paper",
                            "abstract": "abstract text",
                            "publicationDate": "2020-01-01",
                        }
                    }
                ]
            },
        )
    )
    refs = get_references("abc123")
    assert len(refs) == 1
    assert refs[0].paper_id == "ref1"


@respx.mock
def test_get_citations_parses_citing_paper():
    respx.get(f"{S2_API}/paper/abc123/citations").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "citingPaper": {
                            "paperId": "cit1",
                            "title": "A later paper",
                            "abstract": "abstract text",
                            "publicationDate": "2025-01-01",
                        }
                    }
                ]
            },
        )
    )
    cites = get_citations("abc123")
    assert len(cites) == 1
    assert cites[0].paper_id == "cit1"


@respx.mock
def test_get_openalex_references_and_citations():
    respx.get(f"{OPENALEX_API}/works/doi:10.48550/arXiv.2401.12345").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "https://openalex.org/Wseed",
                "referenced_works": ["https://openalex.org/Wref"],
            },
        )
    )
    respx.get(f"{OPENALEX_API}/works").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/Wref",
                            "title": "Reference",
                            "publication_date": "2020-01-01",
                            "abstract_inverted_index": {},
                            "ids": {"openalex": "https://openalex.org/Wref"},
                        }
                    ]
                },
            ),
            httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/Wcite",
                            "title": "Citation",
                            "publication_date": "2025-01-01",
                            "abstract_inverted_index": {},
                            "ids": {"openalex": "https://openalex.org/Wcite"},
                        }
                    ]
                },
            ),
        ]
    )

    from atlas.retrieval.search import Candidate

    seed = Candidate("2401.12345", "Seed", "", "2024-01-01", "arxiv")
    refs = get_openalex_references(seed)
    cites = get_openalex_citations(seed)

    assert refs[0].title == "Reference"
    assert cites[0].title == "Citation"


def test_date_cap_filters_out_papers_after_cutoff():
    from atlas.retrieval.search import Candidate

    candidates = [
        Candidate("p1", "old", "abs", "2023-01-01", "arxiv"),
        Candidate("p2", "new", "abs", "2025-06-01", "arxiv"),
        Candidate("p3", "undated", "abs", None, "arxiv"),
    ]
    capped = date_cap(candidates, before="2024-01-01")
    assert {c.paper_id for c in capped} == {"p1", "p3"}
