"""Citation expansion within near clusters (§4.2 step 5)."""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from atlas.retrieval.search import (
    Candidate,
    get_citations,
    get_openalex_citations,
    get_openalex_references,
    get_references,
    s2_paper_id,
)


@dataclass(frozen=True, slots=True)
class DrillResult:
    """Outcome of a citation-graph expansion.

    `n_failed` (S2 lookups that raised — 429/404/timeout) is kept DISTINCT from
    an S2 call that legitimately returned zero edges: a rate-limited hop that
    silently looks like "no references found" would produce an artifactually
    bad recall number, the mirror of a false positive. Callers (Exp B) must
    report `n_failed` alongside recall so a throttled run is never read as a
    retrieval failure of the method itself.

    `in_degree` counts, per candidate key (arxiv_key() if resolvable else
    paper_id), how many (seed, edge_fn) hops surfaced it — i.e. how many
    drill-seed papers cite or are cited by it. This is the signal the
    pool-ranking spec called "graph features (in-pool citation count, hop
    distance)": a seminal paper is, by construction, the node most of the
    seed neighborhood points at, which is recency-blind and immune to the
    lexical-drift bias that defeats SPECTER cosine alone. Counted BEFORE the
    seen-dedup below, so multiplicity survives even though `candidates` itself
    is deduplicated."""

    candidates: list[Candidate]
    in_degree: dict[str, int]
    n_ok: int      # S2 edge lookups that succeeded (may return 0 edges)
    n_failed: int  # S2 edge lookups that raised (throttle / not-found / network)


def drill(
    seed_papers: list[Candidate],
    client: httpx.Client | None = None,
    *,
    provider: str = "s2_openalex",
) -> DrillResult:
    """Pull references + citers of each seed paper via the S2 citation graph.

    arXiv seed ids are reformatted for S2 (`arXiv:<id>`, version stripped) so
    the lookup resolves; each edge call is isolated so one throttled/404 hop
    can't abort the whole expansion — it's counted in `n_failed` instead.

    `provider="s2_openalex"` first tries S2 and then falls back to OpenAlex for
    a failed edge lookup. This removes S2 as Atlas's single point of failure
    while preserving the historical benchmark path when S2 is available.
    """
    expanded: list[Candidate] = []
    seen = {p.paper_id for p in seed_papers}
    in_degree: dict[str, int] = {}
    n_ok = n_failed = 0
    for paper in seed_papers:
        pid = s2_paper_id(paper)
        edge_fns = _edge_functions(provider)
        for edge_fn in edge_fns:
            try:
                edges = edge_fn(paper, pid, client)
                n_ok += 1
            except Exception:  # noqa: BLE001 — throttle/404/network, counted not raised
                n_failed += 1
                continue
            for c in edges:
                if not c.paper_id:
                    continue
                key = c.arxiv_key() or c.paper_id
                in_degree[key] = in_degree.get(key, 0) + 1
                if c.paper_id not in seen:
                    seen.add(c.paper_id)
                    expanded.append(c)
    return DrillResult(candidates=expanded, in_degree=in_degree, n_ok=n_ok, n_failed=n_failed)


def _edge_functions(provider: str):
    if provider == "s2":
        return (_s2_references, _s2_citations)
    if provider == "openalex":
        return (_openalex_references, _openalex_citations)
    if provider == "s2_openalex":
        return (
            _s2_refs_then_openalex,
            _s2_cites_then_openalex,
        )
    raise ValueError("provider must be 's2', 'openalex', or 's2_openalex'")


def _s2_references(_paper: Candidate, pid: str, client: httpx.Client | None) -> list[Candidate]:
    return get_references(pid, client=client)


def _s2_citations(_paper: Candidate, pid: str, client: httpx.Client | None) -> list[Candidate]:
    return get_citations(pid, client=client)


def _openalex_references(paper: Candidate, _pid: str, client: httpx.Client | None) -> list[Candidate]:
    return get_openalex_references(paper, client=client)


def _openalex_citations(paper: Candidate, _pid: str, client: httpx.Client | None) -> list[Candidate]:
    return get_openalex_citations(paper, client=client)


def _s2_refs_then_openalex(paper: Candidate, pid: str, client: httpx.Client | None) -> list[Candidate]:
    try:
        return get_references(pid, client=client)
    except Exception:
        return get_openalex_references(paper, client=client)


def _s2_cites_then_openalex(paper: Candidate, pid: str, client: httpx.Client | None) -> list[Candidate]:
    try:
        return get_citations(pid, client=client)
    except Exception:
        return get_openalex_citations(paper, client=client)
