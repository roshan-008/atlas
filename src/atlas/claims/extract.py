"""Claim extraction + grounding — the first semantic step of v2 (evidence-based
scientific reasoning, not just retrieval).

Two separable capabilities, benchmarked separately (bench/claims_bench.py):

  1. EXTRACTION: proposal text -> atomic, independently-checkable claims.
     LLM-driven (`extract_claims`), same contract as `agents/proposer.decompose`
     (near-verbatim decomposition, not elaboration) but returned as plain
     strings so it's usable outside the Claim/Mission kernel objects, and
     reusable directly against gold excerpts in the benchmark.
  2. GROUNDING: for each extracted claim, which sentence-level SourceSpan of
     the source text does it originate from? This is deterministic (no LLM),
     token-Jaccard best-match against `ingest.spanner.spanify` output — the
     same near-verbatim assumption that justifies extraction (§ above) is what
     makes a lexical-overlap match reliable instead of needing an embedding
     model. A claim that matches no span above the threshold is left
     ungrounded rather than force-assigned (an ungrounded claim is a signal to
     investigate, not silently discarded).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from atlas.agents.llm import DEFAULT_MODEL, complete_structured
from atlas.ingest.spanner import spanify
from atlas.kernel.objects import SourceSpan

_SYSTEM_PROMPT = (
    "You decompose a research proposal excerpt into atomic, independently-checkable "
    "claims. Each atom is a single testable idea, stripped of hedging and "
    "rhetorical framing. Stay close to the source wording — this is decomposition, "
    "not elaboration or paraphrase. Do not invent claims not present in the text."
)

# Grounding: a claim whose best-matching span scores below this is left
# ungrounded rather than force-assigned to a wrong sentence.
DEFAULT_GROUND_THRESHOLD = 0.3

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN.findall(text.lower()))


class _ExtractedClaim(BaseModel):
    text: str = Field(description="a single atomic, independently-checkable claim")


class _ExtractionResult(BaseModel):
    claims: list[_ExtractedClaim]


def extract_claims(text: str, *, model: str = DEFAULT_MODEL) -> list[str]:
    """Decompose `text` into atomic claim strings (LLM, no grounding)."""
    prompt = (
        "Decompose the following text into atomic claims. "
        'Respond with JSON: {"claims": [{"text": "..."}, ...]}.\n\n'
        f"TEXT:\n{text}"
    )
    result = complete_structured(prompt, _ExtractionResult, model=model, system=_SYSTEM_PROMPT)
    return [c.text for c in result.claims if c.text.strip()]


@dataclass(frozen=True, slots=True)
class GroundingMatch:
    span_id: str | None  # None if nothing cleared the threshold
    score: float  # token-Jaccard of the winning span, 0.0 if ungrounded
    quote: str | None = None
    char_start: int | None = None
    char_end: int | None = None


def ground_claim(
    claim_text: str, spans: list[SourceSpan], *, threshold: float = DEFAULT_GROUND_THRESHOLD
) -> GroundingMatch:
    """Best-matching span for `claim_text` by token-Jaccard overlap. Deterministic
    and threshold-gated: near-verbatim decomposition means the right span shares
    most of its tokens with the claim, so lexical overlap is a reliable, cheap
    signal — no embedding model needed for this step."""
    claim_tok = _tokens(claim_text)
    if not claim_tok:
        return GroundingMatch(None, 0.0)
    best_span: SourceSpan | None = None
    best_score = 0.0
    for span in spans:
        span_tok = _tokens(span.text)
        if not span_tok:
            continue
        overlap = len(claim_tok & span_tok)
        union = len(claim_tok | span_tok)
        score = overlap / union if union else 0.0
        if score > best_score:
            best_span, best_score = span, score
    if best_score < threshold:
        return GroundingMatch(None, best_score)
    assert best_span is not None
    return GroundingMatch(
        best_span.span_id,
        best_score,
        quote=best_span.text,
        char_start=best_span.location.char_start,
        char_end=best_span.location.char_end,
    )


@dataclass(frozen=True, slots=True)
class GroundedClaim:
    text: str
    span_id: str | None
    grounding_score: float
    quote: str | None = None
    char_start: int | None = None
    char_end: int | None = None


def extract_and_ground(
    text: str, doc_id: str, *, model: str = DEFAULT_MODEL,
    threshold: float = DEFAULT_GROUND_THRESHOLD,
) -> list[GroundedClaim]:
    """Extract claims from `text` and ground each to a sentence-level span of
    the same text (doc_type="proposal", per `ingest.spanner.spanify`)."""
    spans = spanify(text, doc_id, doc_type="proposal")
    claims = extract_claims(text, model=model)
    out = []
    for c in claims:
        match = ground_claim(c, spans, threshold=threshold)
        out.append(
            GroundedClaim(
                text=c,
                span_id=match.span_id,
                grounding_score=match.score,
                quote=match.quote,
                char_start=match.char_start,
                char_end=match.char_end,
            )
        )
    return out
