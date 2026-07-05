import numpy as np

from atlas.retrieval.cluster import cluster_embeddings


def test_cluster_embeddings_below_min_size_returns_single_cluster():
    embeddings = np.random.rand(1, 8)
    labels = cluster_embeddings(embeddings, min_cluster_size=2)
    assert list(labels) == [0]


def test_cluster_embeddings_separates_distinct_groups():
    rng = np.random.default_rng(0)
    group_a = rng.normal(loc=0.0, scale=0.01, size=(5, 4))
    group_b = rng.normal(loc=10.0, scale=0.01, size=(5, 4))
    embeddings = np.vstack([group_a, group_b])

    labels = cluster_embeddings(embeddings, min_cluster_size=2)
    assert len(labels) == 10
    labels_a = set(labels[:5])
    labels_b = set(labels[5:])
    # each half should be internally consistent and distinct from the other half
    assert len(labels_a) == 1
    assert len(labels_b) == 1
    assert labels_a != labels_b


def test_cluster_embeddings_returns_label_per_row():
    embeddings = np.random.rand(6, 4)
    labels = cluster_embeddings(embeddings, min_cluster_size=2)
    assert len(labels) == 6
