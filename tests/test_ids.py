from atlas.retrieval.ids import (
    IdentityIndex,
    canonical_key,
    candidate_ids,
    normalize_arxiv,
    normalize_doi,
    normalize_openalex,
)
from atlas.retrieval.search import Candidate


def _cand(**kwargs) -> Candidate:
    defaults = dict(paper_id="x", title="T", abstract="", published=None, source="s2")
    defaults.update(kwargs)
    return Candidate(**defaults)


def test_normalize_arxiv_strips_versions_and_urls():
    assert normalize_arxiv("2312.00752v3") == "2312.00752"
    assert normalize_arxiv("arXiv:2312.00752") == "2312.00752"
    assert normalize_arxiv("https://arxiv.org/abs/2312.00752v1") == "2312.00752"
    assert normalize_arxiv("10.48550/arXiv.2312.00752") == "2312.00752"
    assert normalize_arxiv("cs.LG/0701001v2") == "cs.lg/0701001"
    assert normalize_arxiv("not-an-id") is None
    assert normalize_arxiv(None) is None


def test_normalize_doi_and_openalex():
    assert normalize_doi("https://doi.org/10.1000/XYZ") == "10.1000/xyz"
    assert normalize_doi("doi:10.1000/xyz") == "10.1000/xyz"
    assert normalize_doi("W1234") is None
    assert normalize_openalex("https://openalex.org/W123") == "W123"
    assert normalize_openalex("w123") == "W123"
    assert normalize_openalex("10.1000/xyz") is None


def test_candidate_ids_folds_arxiv_doi_into_arxiv_namespace():
    candidate = _cand(
        paper_id="W99", source="openalex", doi="10.48550/arXiv.2106.09685",
        openalex_id="https://openalex.org/W99",
    )
    ids = candidate_ids(candidate)
    assert "arxiv:2106.09685" in ids
    assert "openalex:W99" in ids
    assert not any(i.startswith("doi:") for i in ids)


def test_canonical_key_prefers_arxiv_over_doi_over_openalex():
    candidate = _cand(
        paper_id="s2abc", source="s2", arxiv_id="2106.09685v2", doi="10.1/x",
        openalex_id="W5",
    )
    assert canonical_key(candidate) == "arxiv:2106.09685"
    no_arxiv = _cand(paper_id="s2abc", source="s2", doi="10.1/x", openalex_id="W5")
    assert canonical_key(no_arxiv) == "doi:10.1/x"
    only_s2 = _cand(paper_id="s2abc", source="s2")
    assert canonical_key(only_s2) == "s2:s2abc"


def test_identity_index_merges_across_providers():
    index = IdentityIndex()
    # Same paper, three provider views: arXiv record; OpenAlex record carrying
    # the arXiv DOI; S2 record sharing the OpenAlex id via DOI chain.
    arxiv = _cand(paper_id="2005.11401v1", source="arxiv")
    openalex = _cand(
        paper_id="W1", source="openalex", openalex_id="W1",
        doi="10.48550/arXiv.2005.11401",
    )
    s2_only = _cand(paper_id="s2sha", source="s2", openalex_id="W1")
    index.add(arxiv)
    index.add(openalex)
    index.add(s2_only)
    assert index.resolve(arxiv) == "arxiv:2005.11401"
    assert index.resolve(openalex) == "arxiv:2005.11401"
    assert index.resolve(s2_only) == "arxiv:2005.11401"
    assert index.same(arxiv, s2_only)


def test_identity_index_keeps_distinct_papers_separate():
    index = IdentityIndex()
    a = _cand(paper_id="2005.11401v1", source="arxiv")
    b = _cand(paper_id="2002.08909v1", source="arxiv")
    assert not index.same(a, b)
