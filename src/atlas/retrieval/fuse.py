"""Hybrid rank fusion — RRF + semantic + graph + citation + age signals.

The measured Stage-1 ranker (`rank.rank_candidates`) is an interleave of
single-signal orderings. Its residual failures are *ranking-depth* misses:
the target is in the pool but sits at rank 38–61 because one weak signal
(lexical/SPECTER cosine on a terse proposal) dominates its fate. This module
fuses independent signals into one score so a paper that is mediocre on
similarity but strong on citation lineage (GCN, Dropout) or query consensus
(retrieved by many independent queries) still surfaces inside a top-20 cut.

Signals, each rank-normalized to [0, 1] within the pool:
- similarity: embedding cosine of proposal vs "title. abstract"
- rrf:        reciprocal-rank fusion over per-query result rankings — query
              consensus; robust to any single query's noise
- graph:      drill in-degree (how many seed hops point at the paper)
- citation:   provider `cited_by_count` where known (log-scaled)
- age:        older-first prior — in prior-art mode the *seminal* paper is by
              construction not younger than its follow-ups

All weights are explicit and sum-normalized; `floor_boost` preserves the
measured ranker's guarantee that strongly graph-qualified nodes cannot be
buried by a bad similarity score.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from atlas.retrieval.embed import embed_texts
from atlas.retrieval.ids import canonical_key
from atlas.retrieval.rank import IN_DEGREE_FLOOR
from atlas.retrieval.search import Candidate

RRF_K = 60  # standard reciprocal-rank-fusion damping constant


@dataclass(frozen=True, slots=True)
class FuseWeights:
    similarity: float = 0.30
    keyword: float = 0.20
    rrf: float = 0.20
    graph: float = 0.15
    citation: float = 0.10
    age: float = 0.05


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    candidate: Candidate
    rank: int
    score: float
    similarity: float
    keyword: float
    rrf: float
    in_degree: int
    cited_by: int


def rrf_scores(rankings: Sequence[Sequence[str]], *, k: int = RRF_K) -> dict[str, float]:
    """Reciprocal-rank fusion: sum of 1/(k + rank) across every ranking a key
    appears in. Keys are canonical identity keys, not provider ids, so the same
    paper surfaced by two providers accumulates consensus instead of splitting."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + position)
    return scores


def _rank_normalize(values: list[float]) -> list[float]:
    """Map raw signal values to [0, 1] by rank (ties share the mean rank).
    Rank normalization is deliberately scale-free: cosine ∈ [~0.2, ~0.9],
    citations ∈ [0, 10^5] and RRF ∈ [0, ~0.5] all become comparable."""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [1.0]
    order = sorted(range(n), key=lambda i: values[i])
    normalized = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0
        for pos in range(i, j + 1):
            normalized[order[pos]] = mean_rank / (n - 1)
        i = j + 1
    return normalized


def _published_year(candidate: Candidate) -> int | None:
    if not candidate.published or len(candidate.published) < 4:
        return None
    try:
        return int(candidate.published[:4])
    except ValueError:
        return None


def fuse_rank(
    proposal: str,
    pool: list[Candidate],
    *,
    in_degree: dict[str, int] | None = None,
    query_rankings: Sequence[Sequence[str]] | None = None,
    embed: Callable[[list[str]], np.ndarray] = embed_texts,
    weights: FuseWeights = FuseWeights(),
    key_fn: Callable[[Candidate], str] = canonical_key,
    floor: int = IN_DEGREE_FLOOR,
    floor_boost: float = 0.3,
) -> list[FusedCandidate]:
    """Rank `pool` by the fused score. `in_degree` and `query_rankings` must be
    keyed by the same `key_fn` identity keys (default: cross-provider
    `canonical_key`)."""
    if not pool:
        return []
    in_degree = in_degree or {}
    keys = [key_fn(candidate) for candidate in pool]

    texts = [f"{c.title}. {c.abstract or ''}".strip() for c in pool]
    vectors = embed([proposal] + texts)
    if vectors.shape[0] != len(pool) + 1:
        raise ValueError("embedding backend returned the wrong number of rows")
    similarities = [float(s) for s in (vectors[1:] @ vectors[0])]

    rrf_by_key = rrf_scores(query_rankings or [])
    rrf_raw = [rrf_by_key.get(key, 0.0) for key in keys]
    graph_raw = [float(in_degree.get(key, 0)) for key in keys]
    citation_raw = [math.log1p(c.cited_by_count or 0) for c in pool]
    # Older-first prior: negate year so rank normalization sends old -> 1.0.
    # Unknown years get the youngest year (no unearned age credit).
    years = [_published_year(c) for c in pool]
    max_year = max((y for y in years if y is not None), default=0)
    age_raw = [-(y if y is not None else max_year) for y in years]

    # Lexical / keyword term-frequency match score
    query_terms = set(re.findall(r"[a-zA-Z0-9]+", proposal.lower())) - {
        "a", "an", "the", "of", "for", "to", "in", "on", "with", "and", "or", "is", "are", "we", "our", "this", "that"
    }
    keyword_raw = []
    for c in pool:
        title_words = set(re.findall(r"[a-zA-Z0-9]+", (c.title or "").lower()))
        abstract_words = set(re.findall(r"[a-zA-Z0-9]+", (c.abstract or "").lower()))
        if not query_terms:
            kw_score = 0.0
        else:
            title_hits = len(query_terms & title_words)
            abs_hits = len(query_terms & abstract_words)
            kw_score = (title_hits * 3.0 + abs_hits * 1.0) / len(query_terms)
        keyword_raw.append(kw_score)

    sim_n = _rank_normalize(similarities)
    kw_n = _rank_normalize(keyword_raw)
    rrf_n = _rank_normalize(rrf_raw)
    graph_n = _rank_normalize(graph_raw)
    cite_n = _rank_normalize(citation_raw)
    age_n = _rank_normalize(age_raw)

    total_weight = (
        weights.similarity + weights.keyword + weights.rrf + weights.graph + weights.citation + weights.age
    )
    scores = []
    for i in range(len(pool)):
        score = (
            weights.similarity * sim_n[i]
            + weights.keyword * kw_n[i]
            + weights.rrf * rrf_n[i]
            + weights.graph * graph_n[i]
            + weights.citation * cite_n[i]
            + weights.age * age_n[i]
        ) / total_weight
        if in_degree.get(keys[i], 0) >= floor and sim_n[i] >= 0.5:
            score += floor_boost
        scores.append(score)

    order = sorted(range(len(pool)), key=lambda i: (scores[i], sim_n[i]), reverse=True)
    return [
        FusedCandidate(
            candidate=pool[i],
            rank=rank,
            score=round(scores[i], 6),
            similarity=similarities[i],
            keyword=keyword_raw[i],
            rrf=rrf_raw[i],
            in_degree=int(in_degree.get(keys[i], 0)),
            cited_by=int(pool[i].cited_by_count or 0),
        )
        for rank, i in enumerate(order, 1)
    ]
