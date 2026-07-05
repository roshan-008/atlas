"""Measured Stage-1 ranker.

The first correction added a hard in-pool citation in-degree floor, which
rescued cases like LoRA where the old seminal was reached by multiple drill
seeds. A later live note showed GCN/Dropout can still have in_degree=1 in a
5-seed pool, so a pure floor is too brittle. The product ranker is therefore
recall-oriented: floor-qualified graph nodes still jump up, and the remaining
pool is a deduplicated interleave of semantic similarity, graph degree, and
older citation-neighborhood candidates. That gives old lexical-drift seminals
a path into the retained set without pretending the live re-sweep has already
cleared the bar.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from atlas.retrieval.embed import embed_texts
from atlas.retrieval.search import Candidate

IN_DEGREE_FLOOR = 2


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    candidate: Candidate
    rank: int
    similarity: float
    in_degree: int
    hop_distance: int


def _candidate_key(candidate: Candidate) -> str:
    return candidate.arxiv_key() or candidate.paper_id


def _published_year(candidate: Candidate) -> int | None:
    if not candidate.published or len(candidate.published) < 4:
        return None
    try:
        return int(candidate.published[:4])
    except ValueError:
        return None


def _interleave_orders(*orders: list[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    max_len = max((len(order) for order in orders), default=0)
    for pos in range(max_len):
        for order in orders:
            if pos >= len(order):
                continue
            index = order[pos]
            if index not in seen:
                seen.add(index)
                out.append(index)
    return out


def rank_candidates(
    proposal: str,
    pool: list[Candidate],
    in_degree: dict[str, int],
    *,
    seed_keys: set[str] | None = None,
    embed: Callable[[list[str]], np.ndarray] = embed_texts,
    floor: int = IN_DEGREE_FLOOR,
) -> list[RankedCandidate]:
    texts = [f"{candidate.title}. {candidate.abstract or ''}".strip() for candidate in pool]
    if not texts:
        return []
    vectors = embed([proposal] + texts)
    if vectors.shape[0] != len(pool) + 1:
        raise ValueError("embedding backend returned the wrong number of rows")
    similarities = vectors[1:] @ vectors[0]

    keys = [_candidate_key(candidate) for candidate in pool]
    seeds = seed_keys or set()

    floor_order = sorted(
        [index for index, key in enumerate(keys) if in_degree.get(key, 0) >= floor],
        key=lambda index: (
            in_degree.get(keys[index], 0),
            float(similarities[index]),
            _published_year(pool[index]) is not None,
            -(_published_year(pool[index]) or 9999),
        ),
        reverse=True,
    )
    floor_seen = set(floor_order)
    remainder = [index for index in range(len(pool)) if index not in floor_seen]

    similarity_order = sorted(
        remainder,
        key=lambda index: float(similarities[index]),
        reverse=True,
    )
    graph_order = sorted(
        remainder,
        key=lambda index: (
            in_degree.get(keys[index], 0),
            float(similarities[index]),
        ),
        reverse=True,
    )
    age_order = sorted(
        [index for index in remainder if _published_year(pool[index]) is not None],
        key=lambda index: (
            _published_year(pool[index]) or 9999,
            -in_degree.get(keys[index], 0),
            -float(similarities[index]),
        ),
    )
    seed_order = sorted(
        [index for index in remainder if keys[index] in seeds],
        key=lambda index: float(similarities[index]),
        reverse=True,
    )

    order = floor_order + _interleave_orders(
        similarity_order,
        graph_order,
        age_order,
        seed_order,
    )
    # Defensive fallback: if every optional order was empty, preserve every row.
    if len(order) != len(pool):
        missing = [index for index in range(len(pool)) if index not in set(order)]
        order.extend(missing)

    return [
        RankedCandidate(
            candidate=pool[index],
            rank=rank,
            similarity=float(similarities[index]),
            in_degree=in_degree.get(keys[index], 0),
            hop_distance=0 if keys[index] in seeds else 1,
        )
        for rank, index in enumerate(order, 1)
    ]


def _legacy_floor_order(
    pool: list[Candidate],
    similarities: np.ndarray,
    in_degree: dict[str, int],
    floor: int,
) -> list[int]:
    """Kept only as a reference for old benchmark reports."""
    return sorted(
        range(len(pool)),
        key=lambda index: (
            in_degree.get(_candidate_key(pool[index]), 0) >= floor,
            float(similarities[index]),
        ),
        reverse=True,
    )
