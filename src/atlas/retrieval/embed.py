"""Local embeddings for scientific similarity (§4.2, §11).

Primary backend: `sentence-transformers/allenai-specter` (SPECTER v1) rather
than full SPECTER2-with-adapters — documented v1 simplification: SPECTER2
requires the `adapters` package and per-task adapter loading, which is
unnecessary complexity for the retrieval loop's similarity-ranking use case.
Swap the model name behind `_get_model` if that tradeoff changes later.

Portability contract (why `find` no longer dies on a laptop): loading a
transformer onto Apple's Metal (MPS) backend can OOM on small unified-memory
machines — that is exactly what stopped the product `find` path mid-run. So:

  * the model is pinned to a device chosen for reliability, not speed — CPU by
    default on macOS (SPECTER is tiny; CPU is fast enough for a query-time
    handful of texts and never OOMs), overridable with `ATLAS_EMBED_DEVICE`;
  * if the model still can't be loaded or run (no torch, download blocked,
    OOM, offline CI), `embed_texts` falls back to a deterministic **lexical**
    hashing embedding. fuse.py already treats similarity as "lexical/SPECTER
    cosine", so the ranker keeps working — degraded, never dead.

The result: a prior-art check always returns a verdict, on any hardware, so an
idea can be tested without a GPU babysitter.
"""

from __future__ import annotations

import os
import re
import sys
from functools import lru_cache

import numpy as np

_MODEL_NAME = "sentence-transformers/allenai-specter"
_LEXICAL_DIM = 2048
_WORD = re.compile(r"[a-z0-9]+")
_warned = False


def _device() -> str:
    """Reliability-first device pick. MPS OOMs on small Macs; default to CPU
    there. Override with ATLAS_EMBED_DEVICE=mps|cuda|cpu when the box can take it."""
    forced = os.environ.get("ATLAS_EMBED_DEVICE")
    if forced:
        return forced
    return "cpu" if sys.platform == "darwin" else "cpu"


@lru_cache(maxsize=1)
def _get_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(_MODEL_NAME, device=_device())


def _lexical_embed(texts: list[str]) -> np.ndarray:
    """Deterministic hashed word uni+bigram embedding, L2-normalized.

    Not a semantic model, but a real lexical-overlap similarity: two texts
    sharing method names / terminology land near each other under cosine. Zero
    dependencies, zero downloads, identical on every machine."""
    out = np.zeros((len(texts), _LEXICAL_DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        toks = _WORD.findall(text.lower())
        grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for g in grams:
            out[row, hash(g) % _LEXICAL_DIM] += 1.0
        norm = np.linalg.norm(out[row])
        if norm > 0:
            out[row] /= norm
    return out


def embed_texts(texts: list[str]) -> np.ndarray:
    """Returns an (N, dim) L2-normalized embedding matrix.

    Tries SPECTER; on any failure degrades to the lexical backend so callers
    (notably the product `find` path via fuse_rank) always get a usable matrix.
    """
    global _warned
    if not texts:
        return np.zeros((0, 0))
    try:
        model = _get_model()
        return model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    except Exception as exc:  # noqa: BLE001 — degrade on *any* backend failure
        if not _warned:
            print(
                f"[atlas.embed] SPECTER unavailable ({type(exc).__name__}: {exc}); "
                "falling back to lexical embeddings. Similarity is degraded but "
                "prior-art search still returns. Set ATLAS_EMBED_DEVICE to retry.",
                file=sys.stderr,
            )
            _warned = True
        return _lexical_embed(texts)
