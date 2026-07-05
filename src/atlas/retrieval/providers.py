"""Retriever plugin interface.

Atlas should look like a small research platform, not a pile of hard-coded
`if provider == ...` branches. New scholarly sources implement `Retriever`
and register with `RetrieverRegistry`; callers consume typed `Candidate`
objects regardless of provider.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol

import httpx

from atlas.retrieval.search import (
    Candidate,
    search_arxiv,
    search_crossref,
    search_openalex,
    search_semantic_scholar,
)


class Retriever(Protocol):
    name: str

    def search(
        self,
        query: str,
        *,
        max_results: int = 20,
        client: httpx.Client | None = None,
        before: str | None = None,
    ) -> list[Candidate]:
        """Return typed candidates for one query. `before` (ISO date) is a
        point-in-time cap the provider should push server-side when it can;
        callers still re-filter with `date_cap` (§14.3)."""


SearchFunction = Callable[..., list[Candidate]]


def _accepts_before(fn: Callable) -> bool:
    """True when `fn` can take a `before=` kwarg. Wrapped search functions are
    arbitrary callables; date caps are forwarded only to functions that declare
    them — everything else still gets the client-side `date_cap` hedge."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    params = sig.parameters.values()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return True
    return "before" in sig.parameters


@dataclass(frozen=True, slots=True)
class FunctionRetriever:
    name: str
    search_fn: SearchFunction

    def search(
        self,
        query: str,
        *,
        max_results: int = 20,
        client: httpx.Client | None = None,
        before: str | None = None,
    ) -> list[Candidate]:
        if before is not None and _accepts_before(self.search_fn):
            return self.search_fn(
                query, max_results=max_results, client=client, before=before
            )
        return self.search_fn(query, max_results=max_results, client=client)


class RetrieverRegistry:
    def __init__(self, retrievers: Iterable[Retriever] = ()):
        self._retrievers: dict[str, Retriever] = {}
        for retriever in retrievers:
            self.register(retriever)

    def register(self, retriever: Retriever) -> None:
        if not retriever.name.strip():
            raise ValueError("retriever name must be non-empty")
        if retriever.name in self._retrievers:
            raise ValueError(f"retriever {retriever.name!r} is already registered")
        self._retrievers[retriever.name] = retriever

    def get(self, name: str) -> Retriever:
        return self._retrievers[name]

    def all(self) -> tuple[Retriever, ...]:
        return tuple(self._retrievers.values())

    def search_all(
        self,
        query: str,
        *,
        max_results: int = 20,
        client: httpx.Client | None = None,
        before: str | None = None,
    ) -> list[Candidate]:
        candidates: list[Candidate] = []
        for retriever in self.all():
            candidates.extend(
                retriever.search(
                    query, max_results=max_results, client=client, before=before
                )
            )
        return candidates


def default_retrievers() -> tuple[Retriever, ...]:
    return (
        FunctionRetriever("arxiv", search_arxiv),
        FunctionRetriever("openalex", search_openalex),
        FunctionRetriever("crossref", search_crossref),
        FunctionRetriever("semantic_scholar", search_semantic_scholar),
    )


def default_registry() -> RetrieverRegistry:
    return RetrieverRegistry(default_retrievers())
