"""Citation snowballing as a standard retrieval channel (§4.2), not a fallback.

Keyword search misses a seminal paper whenever its name is invented, drifted,
or crowded out — but the citation graph is name-blind: almost any on-topic
paper in the pool is within one or two hops of the seminal it builds on
(Mamba is one hop from any linear-attention survey). Snowballing therefore
runs as a *routine* enrichment step on every retrieval, expanding the most
proposal-similar pool members through references + citations and merging the
neighborhood back into the pool under cross-provider identity keys.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import httpx
import numpy as np

from atlas.retrieval.drill import DrillResult, drill
from atlas.retrieval.embed import embed_texts
from atlas.retrieval.ids import IdentityIndex
from atlas.retrieval.search import Candidate, date_cap


@dataclass(frozen=True, slots=True)
class SnowballResult:
    pool: list[Candidate]
    in_degree: dict[str, int]  # canonical identity key -> seed-hop count
    rounds_run: int
    n_added: int
    n_ok: int
    n_failed: int


def _similarity_order(
    proposal: str, pool: list[Candidate], embed: Callable[[list[str]], np.ndarray]
) -> tuple[list[int], list[float]]:
    texts = [f"{c.title}. {c.abstract or ''}".strip() for c in pool]
    vectors = embed([proposal] + texts)
    similarities = [float(s) for s in vectors[1:] @ vectors[0]]
    order = sorted(range(len(pool)), key=lambda i: similarities[i], reverse=True)
    return order, similarities


def snowball(
    proposal: str,
    pool: list[Candidate],
    *,
    rounds: int = 1,
    top_m: int = 5,
    client: httpx.Client | None = None,
    before: str | None = None,
    embed: Callable[[list[str]], np.ndarray] = embed_texts,
    drill_fn: Callable[..., DrillResult] = drill,
    provider: str = "s2_openalex",
    in_degree: dict[str, int] | None = None,
    min_seed_similarity: float = 0.0,
) -> SnowballResult:
    """Expand `pool` through the citation neighborhood of its most
    proposal-similar members.

    Each round drills the `top_m` most-similar not-yet-expanded candidates and
    merges the neighborhood in. `in_degree` (if given, e.g. from an earlier
    drill) is accumulated under canonical identity keys. `before` date-caps the
    merged pool — snowballing must not reintroduce post-cutoff follow-ups.

    `min_seed_similarity` refuses to drill seeds below the cosine threshold:
    snowballing an off-domain seed amplifies an entire off-domain neighborhood
    (observed live: an IR-classics seed pool burying the real target), and no
    expansion at all beats a poisoned one."""
    identity = IdentityIndex()
    merged: dict[str, Candidate] = {}
    for candidate in pool:
        merged.setdefault(identity.add(candidate), candidate)
    degree: dict[str, int] = dict(in_degree or {})
    expanded_keys: set[str] = set()
    n_added = n_ok = n_failed = 0
    rounds_run = 0

    for _ in range(max(rounds, 0)):
        current = list(merged.values())
        order, similarities = _similarity_order(proposal, current, embed)
        seeds = []
        for index in order:
            if similarities[index] < min_seed_similarity:
                break  # order is similarity-descending; the rest are worse
            key = identity.resolve(current[index])
            if key not in expanded_keys:
                expanded_keys.add(key)
                seeds.append(current[index])
            if len(seeds) >= top_m:
                break
        if not seeds:
            break
        rounds_run += 1
        result = drill_fn(seeds, client=client, provider=provider)
        n_ok += result.n_ok
        n_failed += result.n_failed
        for raw_key, count in result.in_degree.items():
            degree[raw_key] = degree.get(raw_key, 0) + count
        fresh = result.candidates
        if before:
            fresh = date_cap(fresh, before)
        added_this_round = 0
        for candidate in fresh:
            key = identity.add(candidate)
            if key not in merged:
                merged[key] = candidate
                added_this_round += 1
        n_added += added_this_round
        if added_this_round == 0:
            break

    # Re-key accumulated degree counts onto canonical identity keys: drill
    # reports arxiv_key-or-paper_id keys, which the identity index may have
    # merged with a richer record seen under another provider id.
    canonical_degree: dict[str, int] = {}
    for candidate in merged.values():
        key = identity.resolve(candidate)
        raw_keys = {candidate.arxiv_key() or candidate.paper_id, candidate.paper_id}
        total = sum(degree.get(raw, 0) for raw in raw_keys if raw)
        if total:
            canonical_degree[key] = canonical_degree.get(key, 0) + total

    return SnowballResult(
        pool=list(merged.values()),
        in_degree=canonical_degree,
        rounds_run=rounds_run,
        n_added=n_added,
        n_ok=n_ok,
        n_failed=n_failed,
    )
