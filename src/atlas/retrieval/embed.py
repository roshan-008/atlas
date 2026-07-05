"""Local embeddings for scientific similarity (§4.2, §11).

Uses `sentence-transformers/allenai-specter` (SPECTER v1) rather than full
SPECTER2-with-adapters — documented v1 simplification: SPECTER2 requires the
`adapters` package and per-task adapter loading, which is unnecessary
complexity for the retrieval loop's similarity-ranking use case. Swap the
model name behind this one function if that tradeoff changes later.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

_MODEL_NAME = "sentence-transformers/allenai-specter"


@lru_cache(maxsize=1)
def _get_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(_MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Returns an (N, dim) L2-normalized embedding matrix."""
    if not texts:
        return np.zeros((0, 0))
    model = _get_model()
    return model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
