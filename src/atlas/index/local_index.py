"""Local semantic paper index — dense retrieval with zero API dependence.

Why this exists: every live-provider failure mode Atlas has measured
(relevance crowding, throttling, invented-name keyword misses) shares one
root cause — retrieval is outsourced to keyword APIs. A local embedding index
over paper metadata gives Atlas a *semantic* channel: a pure mechanism
description finds "Mamba: Linear-Time Sequence Modeling with Selective State
Spaces" by abstract similarity, with no name, no network, and no rate limit.
It also makes benchmarks rerunnable in CI byte-for-byte.

Design constraints:
- numpy-only similarity (no FAISS dependency; brute-force cosine over a few
  million rows is fine on this scale and exactly reproducible),
- pluggable embedding backend (SPECTER by default; any `list[str] -> ndarray`
  callable works, which is what tests use to stay offline),
- storage is a plain directory: `records.jsonl` + `vectors.npy` + `meta.json`
  — inspectable, diffable, artifact-store friendly.

The public arXiv metadata snapshot (Kaggle `arxiv-metadata-oai-snapshot.json`)
is the intended corpus; `iter_arxiv_snapshot` parses it streaming.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import httpx

from atlas.retrieval.search import Candidate

EmbedFn = Callable[[list[str]], np.ndarray]

_META_NAME = "meta.json"
_RECORDS_NAME = "records.jsonl"
_VECTORS_NAME = "vectors.npy"


@dataclass(frozen=True, slots=True)
class IndexRecord:
    paper_id: str
    title: str
    abstract: str
    published: str | None = None  # ISO date
    doi: str | None = None
    categories: str | None = None

    def text(self) -> str:
        return f"{self.title}. {self.abstract or ''}".strip()


def _default_embed() -> EmbedFn:
    from atlas.retrieval.embed import embed_texts

    return embed_texts


def iter_arxiv_snapshot(
    path: Path,
    *,
    categories: tuple[str, ...] = (),
    limit: int | None = None,
) -> Iterator[IndexRecord]:
    """Stream `IndexRecord`s out of an arXiv OAI metadata snapshot (JSONL).

    `categories` keeps a row when ANY of its arXiv categories starts with any
    given prefix (`cs.LG` matches `cs.LG`; `cs.` matches all of CS)."""
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            cats = str(row.get("categories") or "")
            if categories and not any(
                cat.startswith(prefix) for prefix in categories for cat in cats.split()
            ):
                continue
            published = None
            versions = row.get("versions") or []
            if versions and isinstance(versions, list):
                created = (versions[0] or {}).get("created")
                published = _parse_rfc2822_date(created) if created else None
            record = IndexRecord(
                paper_id=str(row.get("id") or ""),
                title=" ".join(str(row.get("title") or "").split()),
                abstract=" ".join(str(row.get("abstract") or "").split()),
                published=published or row.get("update_date"),
                doi=row.get("doi"),
                categories=cats or None,
            )
            if not record.paper_id or not record.title:
                continue
            yield record
            count += 1
            if limit is not None and count >= limit:
                return


_MONTHS = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}


def _parse_rfc2822_date(text: str) -> str | None:
    """'Mon, 2 Apr 2007 19:18:42 GMT' -> '2007-04-02' (snapshot version dates)."""
    parts = text.replace(",", " ").split()
    try:
        day_idx = next(i for i, p in enumerate(parts) if p.isdigit())
        day = int(parts[day_idx])
        month = _MONTHS[parts[day_idx + 1][:3]]
        year = int(parts[day_idx + 2])
        return f"{year:04d}-{month:02d}-{day:02d}"
    except (StopIteration, KeyError, ValueError, IndexError):
        return None


def build_index(
    records: Iterable[IndexRecord],
    out_dir: Path,
    *,
    embed: EmbedFn | None = None,
    batch_size: int = 256,
) -> "LocalIndex":
    """Embed `records` and persist the index to `out_dir`."""
    embed = embed or _default_embed()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[IndexRecord] = []
    chunks: list[np.ndarray] = []
    batch: list[IndexRecord] = []

    def _flush() -> None:
        if not batch:
            return
        vectors = np.asarray(embed([r.text() for r in batch]), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(batch):
            raise ValueError("embedding backend returned the wrong number of rows")
        chunks.append(vectors)
        rows.extend(batch)
        batch.clear()

    for record in records:
        batch.append(record)
        if len(batch) >= batch_size:
            _flush()
    _flush()

    if not rows:
        raise ValueError("no records to index")
    matrix = np.vstack(chunks)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms

    with (out_dir / _RECORDS_NAME).open("w", encoding="utf-8") as handle:
        for record in rows:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    np.save(out_dir / _VECTORS_NAME, matrix)
    (out_dir / _META_NAME).write_text(
        json.dumps({"count": len(rows), "dim": int(matrix.shape[1])}, indent=2)
    )
    return LocalIndex(records=rows, vectors=matrix, embed=embed)


@dataclass
class LocalIndex:
    records: list[IndexRecord]
    vectors: np.ndarray  # (N, dim), L2-normalized
    embed: EmbedFn

    @classmethod
    def load(cls, index_dir: Path, *, embed: EmbedFn | None = None) -> "LocalIndex":
        records = [
            IndexRecord(**json.loads(line))
            for line in (index_dir / _RECORDS_NAME).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        vectors = np.load(index_dir / _VECTORS_NAME)
        if vectors.shape[0] != len(records):
            raise ValueError(
                f"index corrupt: {vectors.shape[0]} vectors for {len(records)} records"
            )
        return cls(records=records, vectors=vectors, embed=embed or _default_embed())

    def search_keyword(
        self, text: str, *, top_k: int = 20, before: str | None = None
    ) -> list[tuple[IndexRecord, float]]:
        """Lexical keyword term-matching search over title and abstract."""
        import re
        terms = set(re.findall(r"[a-zA-Z0-9]+", text.lower())) - {
            "a", "an", "the", "of", "for", "to", "in", "on", "with", "and", "or", "is", "are"
        }
        if not terms:
            return [(r, 0.0) for r in self.records[:top_k]]
        scores = []
        for record in self.records:
            t_words = set(re.findall(r"[a-zA-Z0-9]+", record.title.lower()))
            a_words = set(re.findall(r"[a-zA-Z0-9]+", (record.abstract or "").lower()))
            score = (len(terms & t_words) * 3.0 + len(terms & a_words) * 1.0) / len(terms)
            scores.append(score)
        order = np.argsort(-np.array(scores))
        out: list[tuple[IndexRecord, float]] = []
        for i in order:
            record = self.records[int(i)]
            if before and record.published and record.published >= before:
                continue
            out.append((record, float(scores[int(i)])))
            if len(out) >= top_k:
                break
        return out

    def search(
        self, text: str, *, top_k: int = 20, before: str | None = None, mode: str = "hybrid"
    ) -> list[tuple[IndexRecord, float]]:
        """Top-k search supporting 'hybrid' (semantic vector + keyword lexical), 'semantic', or 'keyword'."""
        if mode == "keyword":
            return self.search_keyword(text, top_k=top_k, before=before)

        # Vector semantic score
        query = np.asarray(self.embed([text]), dtype=np.float32)[0]
        norm = float(np.linalg.norm(query))
        if norm > 0:
            query = query / norm
        sem_scores = self.vectors @ query

        if mode == "semantic":
            scores = sem_scores
        else:
            # Hybrid mode: combine vector cosine with lexical keyword score
            import re
            terms = set(re.findall(r"[a-zA-Z0-9]+", text.lower())) - {
                "a", "an", "the", "of", "for", "to", "in", "on", "with", "and", "or", "is", "are"
            }
            kw_scores = np.zeros(len(self.records), dtype=np.float32)
            if terms:
                for idx, record in enumerate(self.records):
                    t_words = set(re.findall(r"[a-zA-Z0-9]+", record.title.lower()))
                    a_words = set(re.findall(r"[a-zA-Z0-9]+", (record.abstract or "").lower()))
                    kw_scores[idx] = (len(terms & t_words) * 3.0 + len(terms & a_words) * 1.0) / len(terms)
            # Normalize kw_scores to max 1.0
            kw_max = float(np.max(kw_scores)) if len(kw_scores) > 0 else 1.0
            if kw_max > 0:
                kw_scores = kw_scores / kw_max
            scores = 0.6 * sem_scores + 0.4 * kw_scores

        order = np.argsort(-scores)
        out: list[tuple[IndexRecord, float]] = []
        for i in order:
            record = self.records[int(i)]
            if before and record.published and record.published >= before:
                continue
            out.append((record, float(scores[int(i)])))
            if len(out) >= top_k:
                break
        return out


@dataclass
class LocalIndexRetriever:
    """`Retriever` plugin over a `LocalIndex` — semantic search drops into the
    same registry the live providers use."""

    index: LocalIndex
    name: str = "local_index"

    def search(
        self,
        query: str,
        *,
        max_results: int = 20,
        client: httpx.Client | None = None,
        before: str | None = None,
    ) -> list[Candidate]:
        del client  # local — no HTTP involved
        return [
            Candidate(
                paper_id=record.paper_id,
                title=record.title,
                abstract=record.abstract,
                published=record.published,
                source="arxiv" if _looks_arxiv(record.paper_id) else "local",
                doi=record.doi,
            )
            for record, _score in self.index.search(
                query, top_k=max_results, before=before
            )
        ]


def _looks_arxiv(paper_id: str) -> bool:
    import re

    return bool(re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", paper_id))
