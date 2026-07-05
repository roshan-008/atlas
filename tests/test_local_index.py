import json
import zlib

import numpy as np
import pytest

from atlas.index import (
    IndexRecord,
    LocalIndex,
    LocalIndexRetriever,
    build_index,
    iter_arxiv_snapshot,
)


def hash_embed(texts: list[str]) -> np.ndarray:
    """Deterministic bag-of-words hashing embedder (offline test backend)."""
    out = np.zeros((len(texts), 32), dtype=np.float32)
    for i, text in enumerate(texts):
        for token in text.lower().split():
            out[i, zlib.crc32(token.encode()) % 32] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


_RECORDS = [
    IndexRecord("2312.00752", "Mamba selective state space sequence model",
                "linear time selective state space recurrence", published="2023-12-01"),
    IndexRecord("2005.11401", "Retrieval augmented generation knowledge",
                "condition generation on retrieved passages", published="2020-05-22"),
    IndexRecord("1512.03385", "Deep residual learning image recognition",
                "identity shortcut connections residual", published="2015-12-10"),
]


def test_build_load_search_roundtrip(tmp_path):
    build_index(_RECORDS, tmp_path / "idx", embed=hash_embed)
    index = LocalIndex.load(tmp_path / "idx", embed=hash_embed)
    assert len(index.records) == 3
    results = index.search("selective state space recurrence", top_k=2)
    assert results[0][0].paper_id == "2312.00752"
    assert results[0][1] > results[1][1]


def test_search_respects_date_cap(tmp_path):
    build_index(_RECORDS, tmp_path / "idx", embed=hash_embed)
    index = LocalIndex.load(tmp_path / "idx", embed=hash_embed)
    results = index.search("selective state space recurrence", top_k=3, before="2016-01-01")
    ids = [record.paper_id for record, _ in results]
    assert "2312.00752" not in ids
    assert "2005.11401" not in ids
    assert "1512.03385" in ids


def test_retriever_plugin_returns_candidates(tmp_path):
    index = build_index(_RECORDS, tmp_path / "idx", embed=hash_embed)
    retriever = LocalIndexRetriever(index=index)
    out = retriever.search("residual image recognition", max_results=1)
    assert out[0].paper_id == "1512.03385"
    assert out[0].source == "arxiv"  # id shape is arXiv -> benchmark-scoreable
    assert out[0].published == "2015-12-10"


def test_build_index_rejects_empty(tmp_path):
    with pytest.raises(ValueError):
        build_index([], tmp_path / "idx", embed=hash_embed)


def test_load_detects_corruption(tmp_path):
    build_index(_RECORDS, tmp_path / "idx", embed=hash_embed)
    records_file = tmp_path / "idx" / "records.jsonl"
    lines = records_file.read_text().splitlines()
    records_file.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError):
        LocalIndex.load(tmp_path / "idx", embed=hash_embed)


def test_iter_arxiv_snapshot_parses_filters_and_limits(tmp_path):
    rows = [
        {"id": "2312.00752", "title": "Mamba:  Linear-Time\n Modeling",
         "abstract": "  selective\nstate space ", "categories": "cs.LG cs.AI",
         "versions": [{"created": "Fri, 1 Dec 2023 00:00:00 GMT"}]},
        {"id": "2401.11111", "title": "Quantum Chromodynamics Result",
         "abstract": "hadrons", "categories": "hep-ph",
         "versions": [{"created": "Mon, 22 Jan 2024 08:00:00 GMT"}]},
        {"id": "2402.22222", "title": "Another ML Paper", "abstract": "x",
         "categories": "cs.CL", "versions": []},
    ]
    snapshot = tmp_path / "snap.json"
    snapshot.write_text("\n".join(json.dumps(r) for r in rows))

    records = list(iter_arxiv_snapshot(snapshot, categories=("cs.",)))
    assert [r.paper_id for r in records] == ["2312.00752", "2402.22222"]
    assert records[0].title == "Mamba: Linear-Time Modeling"
    assert records[0].published == "2023-12-01"

    limited = list(iter_arxiv_snapshot(snapshot, limit=1))
    assert len(limited) == 1
