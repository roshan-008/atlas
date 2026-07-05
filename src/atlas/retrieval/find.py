"""Product-facing prior-art search with retrieval provenance receipts.

Pipeline: grounded canonicalization -> multi-provider date-capped keyword
search -> citation snowballing (standard channel, not fallback) -> hybrid
rank fusion. Every stage is receipt-ed on the report so a result is auditable:
which queries fired, what the pool size was, how many graph hops failed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import httpx

from atlas.retrieval.cache import CachingClient
from atlas.retrieval.fuse import FusedCandidate, fuse_rank
from atlas.retrieval.ground import grounded_ladder
from atlas.retrieval.ids import IdentityIndex
from atlas.retrieval.ladder import all_queries, build_ladder
from atlas.retrieval.providers import Retriever, default_retrievers
from atlas.retrieval.search import Candidate, date_cap, search_arxiv
from atlas.retrieval.snowball import snowball


@dataclass(frozen=True, slots=True)
class FindReport:
    description: str
    queries: tuple[str, ...]
    results: tuple[FusedCandidate, ...]
    pool_size: int
    drill_failures: int
    date_cap: str | None
    mined_names: tuple[str, ...] = ()
    snowball_added: int = 0


def find_prior_art(
    description: str,
    cache_dir: Path,
    *,
    top_k: int = 10,
    max_queries: int = 8,
    per_query: int = 10,
    snowball_rounds: int = 1,
    snowball_seeds: int = 5,
    before: str | None = None,
    retrievers: tuple[Retriever, ...] | None = None,
    grounded: bool = True,
) -> FindReport:
    with httpx.Client(timeout=90.0, follow_redirects=True) as raw:
        client = CachingClient(raw, cache_dir)

        # --- canonicalize (grounded loop unless disabled) ---
        mined_names: tuple[str, ...] = ()
        if grounded:
            def _titles(query: str) -> list[str]:
                return [
                    c.title
                    for c in search_arxiv(query, max_results=6, client=client, before=before)
                ]

            result = grounded_ladder(description, _titles)
            ladder, mined_names = result.ladder, tuple(result.mined_names)
        else:
            ladder = build_ladder(description)
        queries = all_queries(ladder)[:max_queries]

        # --- multi-provider keyword sweep, date-capped server-side ---
        identity = IdentityIndex()
        seen: dict[str, Candidate] = {}
        query_rankings: list[list[str]] = []
        providers = retrievers or default_retrievers()
        for query in queries:
            for retriever in providers:
                try:
                    candidates = retriever.search(
                        query, max_results=per_query, client=client, before=before
                    )
                except Exception:
                    continue
                if before:
                    candidates = date_cap(candidates, before)
                ranking: list[str] = []
                for candidate in candidates:
                    key = identity.add(candidate)
                    ranking.append(key)
                    seen.setdefault(key, candidate)
                if ranking:
                    query_rankings.append(ranking)

        # --- citation snowballing: standard channel ---
        expanded = snowball(
            description,
            list(seen.values()),
            rounds=snowball_rounds,
            top_m=snowball_seeds,
            client=client,
            before=before,
        )

    ranked = fuse_rank(
        description,
        expanded.pool,
        in_degree=expanded.in_degree,
        query_rankings=query_rankings,
        key_fn=identity.resolve,
    )
    return FindReport(
        description=description,
        queries=tuple(queries),
        results=tuple(ranked[:top_k]),
        pool_size=len(expanded.pool),
        drill_failures=expanded.n_failed,
        date_cap=before,
        mined_names=mined_names,
        snowball_added=expanded.n_added,
    )
