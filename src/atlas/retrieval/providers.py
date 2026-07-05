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
        on_error: Callable[[str, Exception], None] | None = None,
    ) -> list[Candidate]:
        """Best-effort union across providers. A single provider failing (e.g.
        Semantic Scholar throttling with a 429 when no key is set) must NOT sink
        the whole retrieval — otherwise one flaky external API crashes an entire
        mission. Failures are isolated per provider and reported via `on_error`;
        the union of the survivors is returned."""
        candidates: list[Candidate] = []
        for retriever in self.all():
            try:
                candidates.extend(
                    retriever.search(
                        query, max_results=max_results, client=client, before=before
                    )
                )
            except Exception as exc:  # noqa: BLE001 - provider isolation boundary
                if on_error is not None:
                    on_error(retriever.name, exc)
        return candidates


def default_retrievers() -> tuple[Retriever, ...]:
    """The standard stack is the three no-key providers used *together* —
    arXiv + OpenAlex + Crossref cover each other's gaps without an API key.
    Semantic Scholar is opt-in: it throttles hard (429) without `S2_API_KEY`,
    so it only joins the registry when a key is actually present, rather than
    being dead weight that every retrieval has to skip."""
    import os

    retrievers = [
        FunctionRetriever("arxiv", search_arxiv),
        FunctionRetriever("openalex", search_openalex),
        FunctionRetriever("crossref", search_crossref),
    ]
    if os.environ.get("S2_API_KEY"):
        retrievers.append(FunctionRetriever("semantic_scholar", search_semantic_scholar))
    return tuple(retrievers)


def default_registry() -> RetrieverRegistry:
    return RetrieverRegistry(default_retrievers())
