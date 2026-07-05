"""text -> addressable SourceSpans (§3.2).

Span IDs follow "<doc_id>:sec<section>:p<paragraph>:s<sentence>". Paragraphs
split on blank lines, sentences split on terminal punctuation followed by
whitespace — good enough for prose; exotic formatting (tables, code blocks)
is out of scope for v1.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Literal

from atlas.kernel.objects import Location, SourceSpan

_PARA_SPLIT = re.compile(r"\n\s*\n")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def _iter_paragraphs(text: str) -> Iterator[tuple[int, str]]:
    start = 0
    for m in _PARA_SPLIT.finditer(text):
        para = text[start : m.start()]
        if para.strip():
            yield start, para
        start = m.end()
    tail = text[start:]
    if tail.strip():
        yield start, tail


def _iter_sentences(paragraph: str) -> Iterator[tuple[int, str]]:
    start = 0
    for m in _SENTENCE_BOUNDARY.finditer(paragraph):
        sent = paragraph[start : m.start()]
        if sent.strip():
            yield start, sent
        start = m.end()
    tail = paragraph[start:]
    if tail.strip():
        yield start, tail


def spanify(
    text: str,
    doc_id: str,
    doc_type: Literal["paper", "run_artifact", "proposal"],
    section: str | None = None,
) -> list[SourceSpan]:
    """Chunk `text` into sentence-addressable, immutable SourceSpans."""
    spans: list[SourceSpan] = []
    for p_idx, (p_offset, paragraph) in enumerate(_iter_paragraphs(text)):
        for s_idx, (s_offset, sentence) in enumerate(_iter_sentences(paragraph)):
            lead_ws = len(sentence) - len(sentence.lstrip())
            stripped = sentence.strip()
            abs_start = p_offset + s_offset + lead_ws
            abs_end = abs_start + len(stripped)
            span_id = f"{doc_id}:sec{section or '0'}:p{p_idx}:s{s_idx}"
            spans.append(
                SourceSpan.create(
                    span_id=span_id,
                    doc_id=doc_id,
                    location=Location(
                        section=section,
                        paragraph=p_idx,
                        sentence=s_idx,
                        char_start=abs_start,
                        char_end=abs_end,
                    ),
                    text=stripped,
                    doc_type=doc_type,
                )
            )
    return spans
