"""The contract-expand-drill loop (§4.2) — the ceiling on novelty quality.

SEARCH all ladder queries -> EMBED -> CLUSTER -> TRIAGE (only near clusters
proceed) -> DRILL top papers per near cluster -> repeat until SATURATION or
BUDGET fires. The fired condition is returned so the caller can print it in
the report's scope statement (§4.2, §6.1) — "search saturated after 4
rounds" carries a different confidence than "hit budget cap".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from atlas.retrieval.cluster import cluster_embeddings
from atlas.retrieval.drill import DrillResult
from atlas.retrieval.embed import embed_texts
from atlas.retrieval.rank import rank_candidates
from atlas.retrieval.search import Candidate

StopReason = Literal["SATURATION", "BUDGET"]

SearchFn = Callable[[str], list[Candidate]]
DrillFn = Callable[[list[Candidate]], list[Candidate]]


@dataclass(frozen=True, slots=True)
class LoopConfig:
    max_iterations: int = 4
    max_papers: int = 200
    similarity_threshold: float = 0.5
    min_cluster_size: int = 2
    rank_final: bool = True
    max_review_candidates: int | None = 100


@dataclass(frozen=True, slots=True)
class LoopResult:
    candidates: tuple[Candidate, ...]
    stop_reason: StopReason
    iterations_run: int
    in_degree: dict[str, int] | None = None
    drill_failures: int = 0
    drill_ok: int = 0


def run_loop(
    atom_text: str,
    queries: list[str],
    search_fn: SearchFn,
    drill_fn: DrillFn,
    config: LoopConfig | None = None,
) -> LoopResult:
    config = config or LoopConfig()

    pool: dict[str, Candidate] = {}
    in_degree: dict[str, int] = {}
    drill_ok = 0
    drill_failures = 0
    atom_embedding = embed_texts([atom_text])[0]

    for iteration in range(1, config.max_iterations + 1):
        new_candidates = [
            c
            for q in queries
            for c in search_fn(q)
            if c.paper_id and c.paper_id not in pool
        ]
        # de-dup within this round too
        round_pool: dict[str, Candidate] = {}
        for c in new_candidates:
            round_pool.setdefault(c.paper_id, c)
        new_candidates = list(round_pool.values())

        if not new_candidates:
            return _result(pool, "SATURATION", iteration, config, atom_text, in_degree, drill_ok, drill_failures)

        for c in new_candidates:
            pool[c.paper_id] = c
        if len(pool) >= config.max_papers:
            return _result(pool, "BUDGET", iteration, config, atom_text, in_degree, drill_ok, drill_failures)

        near = _triage_near_clusters(new_candidates, atom_embedding, config)
        if not near:
            return _result(pool, "SATURATION", iteration, config, atom_text, in_degree, drill_ok, drill_failures)

        drilled_raw = drill_fn(near)
        drilled, degree_delta, ok_delta, failed_delta = _coerce_drill_result(drilled_raw)
        drill_ok += ok_delta
        drill_failures += failed_delta
        for key, value in degree_delta.items():
            in_degree[key] = in_degree.get(key, 0) + value
        added = False
        for c in drilled:
            if c.paper_id and c.paper_id not in pool:
                pool[c.paper_id] = c
                added = True
        if len(pool) >= config.max_papers:
            return _result(pool, "BUDGET", iteration, config, atom_text, in_degree, drill_ok, drill_failures)
        if not added and iteration > 1:
            return _result(pool, "SATURATION", iteration, config, atom_text, in_degree, drill_ok, drill_failures)

    return _result(pool, "BUDGET", config.max_iterations, config, atom_text, in_degree, drill_ok, drill_failures)


def _triage_near_clusters(
    candidates: list[Candidate], atom_embedding: np.ndarray, config: LoopConfig
) -> list[Candidate]:
    """Cluster candidates, keep only members of clusters whose centroid is
    near the atom — the agent reads ~centroids, not every abstract (§4.2 step 4)."""
    abstracts = [c.abstract or c.title for c in candidates]
    embeddings = embed_texts(abstracts)
    if embeddings.shape[0] == 0:
        return []
    labels = cluster_embeddings(embeddings, min_cluster_size=config.min_cluster_size)

    near: list[Candidate] = []
    for label in set(labels):
        if label == -1:
            continue
        idxs = [i for i, l in enumerate(labels) if l == label]
        centroid = embeddings[idxs].mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        sim = float(centroid @ atom_embedding)
        if sim >= config.similarity_threshold:
            near.extend(candidates[i] for i in idxs)
    return near


def _result(
    pool: dict[str, Candidate],
    reason: StopReason,
    iterations: int,
    config: LoopConfig,
    atom_text: str,
    in_degree: dict[str, int],
    drill_ok: int,
    drill_failures: int,
) -> LoopResult:
    items = list(pool.values())[: config.max_papers]
    if config.rank_final and items:
        ranked = rank_candidates(atom_text, items, in_degree, embed=embed_texts)
        items = [item.candidate for item in ranked]
    if config.max_review_candidates is not None:
        items = items[: config.max_review_candidates]
    return LoopResult(
        candidates=tuple(items),
        stop_reason=reason,
        iterations_run=iterations,
        in_degree=dict(in_degree),
        drill_failures=drill_failures,
        drill_ok=drill_ok,
    )


def _coerce_drill_result(value) -> tuple[list[Candidate], dict[str, int], int, int]:
    if isinstance(value, DrillResult):
        return value.candidates, value.in_degree, value.n_ok, value.n_failed
    return list(value), {}, 0, 0
