"""HDBSCAN clustering over the candidate pool, k-means fallback, no k guessing (§4.2, §11)."""

from __future__ import annotations

import numpy as np

HDBSCAN_MIN_ROWS = 20


def _small_pool_labels(embeddings: np.ndarray, min_cluster_size: int) -> np.ndarray:
    """Tiny deterministic fallback for unit/small candidate pools.

    Avoid importing HDBSCAN/sklearn for toy frontiers; split rows into buckets
    along the highest-variance dimension. This is not the production clustering
    path, just a cheap stable grouping when the pool is too small to justify a
    density-clustering dependency.
    """
    n = len(embeddings)
    k = 2 if n >= 2 * min_cluster_size else 1
    if k == 1:
        return np.zeros(n, dtype=int)
    variances = embeddings.var(axis=0)
    axis = int(np.argmax(variances))
    order = np.argsort(embeddings[:, axis])
    labels = np.zeros(n, dtype=int)
    for bucket, indices in enumerate(np.array_split(order, k)):
        labels[indices] = bucket
    return labels


def _kmeans_labels(embeddings: np.ndarray, min_cluster_size: int) -> np.ndarray:
    from sklearn.cluster import KMeans

    n = len(embeddings)
    k = max(1, min(n // min_cluster_size, 8))
    return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(embeddings)


def cluster_embeddings(embeddings: np.ndarray, min_cluster_size: int = 2) -> np.ndarray:
    """Returns a cluster label per row; -1 marks noise (HDBSCAN convention).

    Falls back to k-means (k chosen from pool size, never guessed by a human)
    if HDBSCAN can't form clusters at this pool size, or isn't importable.
    """
    n = len(embeddings)
    if n < min_cluster_size:
        return np.zeros(n, dtype=int)
    if n < HDBSCAN_MIN_ROWS:
        return _small_pool_labels(embeddings, min_cluster_size)

    try:
        import hdbscan

        labels = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size, metric="euclidean"
        ).fit_predict(embeddings)
        if (labels != -1).any():
            return labels
    except Exception:
        pass

    return _kmeans_labels(embeddings, min_cluster_size)
