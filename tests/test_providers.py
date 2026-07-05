import pytest

from atlas.retrieval.providers import FunctionRetriever, RetrieverRegistry
from atlas.retrieval.search import Candidate


def test_function_retriever_returns_typed_candidates():
    def fake_search(query, *, max_results=20, client=None):
        assert query == "flow matching"
        assert max_results == 3
        return [Candidate("p1", "Title", "Abstract", None, "fake")]

    retriever = FunctionRetriever("fake", fake_search)
    results = retriever.search("flow matching", max_results=3)

    assert len(results) == 1
    assert results[0].paper_id == "p1"


def test_registry_rejects_duplicate_provider_names():
    registry = RetrieverRegistry([FunctionRetriever("fake", lambda **kwargs: [])])

    with pytest.raises(ValueError):
        registry.register(FunctionRetriever("fake", lambda **kwargs: []))


def test_registry_search_all_composes_plugins():
    r1 = FunctionRetriever(
        "one",
        lambda query, *, max_results=20, client=None: [
            Candidate("p1", query, "a", None, "one")
        ],
    )
    r2 = FunctionRetriever(
        "two",
        lambda query, *, max_results=20, client=None: [
            Candidate("p2", query, "b", None, "two")
        ],
    )
    registry = RetrieverRegistry([r1, r2])

    results = registry.search_all("x", max_results=1)

    assert [candidate.paper_id for candidate in results] == ["p1", "p2"]
