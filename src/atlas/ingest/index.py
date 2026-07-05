"""LlamaIndex-style document ingestion and indexing primitives."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Protocol

from atlas.kernel.objects import Location, SourceSpan


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    text: str
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start: int
    end: int
    metadata: Mapping[str, str] = field(default_factory=dict)

    def to_source_span(self, *, doc_type: str = "paper") -> SourceSpan:
        return SourceSpan.create(
            span_id=self.chunk_id,
            doc_id=self.doc_id,
            location=Location(char_start=self.start, char_end=self.end),
            text=self.text,
            doc_type=doc_type,  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk_id: str
    doc_id: str
    score: float
    text: str
    metadata: Mapping[str, str] = field(default_factory=dict)


class DocumentParser(Protocol):
    def parse(self, path: Path) -> Document:
        """Load a source file as a typed document."""


class Chunker(Protocol):
    def chunk(self, document: Document) -> tuple[Chunk, ...]:
        """Split a document into indexable chunks."""


class Index(Protocol):
    def add(self, chunks: tuple[Chunk, ...]) -> None:
        """Add chunks to an index."""

    def search(self, query: str, *, top_k: int = 5) -> tuple[SearchHit, ...]:
        """Search indexed chunks."""


class PlainTextParser:
    def parse(self, path: Path) -> Document:
        return Document(
            doc_id=path.stem,
            text=path.read_text(encoding="utf-8"),
            metadata={"path": str(path)},
        )


class SlidingWindowChunker:
    def __init__(self, *, max_chars: int = 1000, overlap: int = 100):
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if overlap < 0 or overlap >= max_chars:
            raise ValueError("overlap must be in [0, max_chars)")
        self.max_chars = max_chars
        self.overlap = overlap

    def chunk(self, document: Document) -> tuple[Chunk, ...]:
        chunks: list[Chunk] = []
        start = 0
        index = 0
        text = document.text
        while start < len(text):
            end = min(len(text), start + self.max_chars)
            chunk_text = text[start:end]
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}:chunk:{index}",
                    doc_id=document.doc_id,
                    text=chunk_text,
                    start=start,
                    end=end,
                    metadata=document.metadata,
                )
            )
            if end == len(text):
                break
            start = end - self.overlap
            index += 1
        return tuple(chunks)


class LexicalInvertedIndex:
    """Tiny persistent BM25-like index for local ingestion tests and fallbacks."""

    def __init__(self):
        self._chunks: dict[str, Chunk] = {}
        self._df: Counter[str] = Counter()
        self._tf: dict[str, Counter[str]] = {}

    def add(self, chunks: tuple[Chunk, ...]) -> None:
        for chunk in chunks:
            terms = Counter(_tokenize(chunk.text))
            if not terms:
                continue
            if chunk.chunk_id in self._chunks:
                continue
            self._chunks[chunk.chunk_id] = chunk
            self._tf[chunk.chunk_id] = terms
            for term in terms:
                self._df[term] += 1

    def search(self, query: str, *, top_k: int = 5) -> tuple[SearchHit, ...]:
        q_terms = Counter(_tokenize(query))
        if not q_terms:
            return ()
        n_docs = max(len(self._chunks), 1)
        scores: dict[str, float] = defaultdict(float)
        for term, q_weight in q_terms.items():
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((n_docs + 1) / (df + 0.5))
            for chunk_id, tf in self._tf.items():
                if term in tf:
                    scores[chunk_id] += q_weight * (1 + math.log(tf[term])) * idf
        hits = []
        for chunk_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]:
            chunk = self._chunks[chunk_id]
            hits.append(
                SearchHit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    score=score,
                    text=chunk.text,
                    metadata=chunk.metadata,
                )
            )
        return tuple(hits)

    def dump(self) -> dict:
        return {
            "chunks": {key: asdict(value) for key, value in self._chunks.items()},
            "df": dict(self._df),
            "tf": {key: dict(value) for key, value in self._tf.items()},
        }

    @classmethod
    def load(cls, payload: Mapping) -> "LexicalInvertedIndex":
        index = cls()
        index._chunks = {
            key: Chunk(**value) for key, value in dict(payload.get("chunks", {})).items()
        }
        index._df = Counter(dict(payload.get("df", {})))
        index._tf = {
            key: Counter(value) for key, value in dict(payload.get("tf", {})).items()
        }
        return index

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.dump(), indent=2, sort_keys=True), encoding="utf-8")


class IngestionPipeline:
    def __init__(
        self,
        *,
        parser: DocumentParser | None = None,
        chunker: Chunker | None = None,
        index: Index | None = None,
    ):
        self.parser = parser or PlainTextParser()
        self.chunker = chunker or SlidingWindowChunker()
        self.index = index or LexicalInvertedIndex()

    def ingest(self, paths: tuple[Path, ...]) -> tuple[Chunk, ...]:
        all_chunks: list[Chunk] = []
        for path in paths:
            document = self.parser.parse(path)
            chunks = self.chunker.chunk(document)
            self.index.add(chunks)
            all_chunks.extend(chunks)
        return tuple(all_chunks)

    def search(self, query: str, *, top_k: int = 5) -> tuple[SearchHit, ...]:
        return self.index.search(query, top_k=top_k)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())

