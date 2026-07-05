"""Local semantic index: offline, reproducible dense retrieval over paper
metadata (LlamaIndex-style ingestion, provider-agnostic plugin surface)."""

from atlas.index.local_index import (
    IndexRecord,
    LocalIndex,
    LocalIndexRetriever,
    build_index,
    iter_arxiv_snapshot,
)

__all__ = [
    "IndexRecord",
    "LocalIndex",
    "LocalIndexRetriever",
    "build_index",
    "iter_arxiv_snapshot",
]
