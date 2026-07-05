"""Novelty Report renderer (§6).

The system never outputs "novel" — absence cannot be proven, and the
failure is asymmetric (§6.1). Verdicts are PRIOR_ART_FOUND,
PARTIALLY_COVERED, or NO_PRIOR_ART_FOUND_IN_SCOPE, always accompanied by a
machine-generated scope statement. A report claim without a backing span ID
cannot be rendered — the renderer enforces the evidence gate too (§6.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from atlas.kernel.objects import Claim, SourceSpan, Verdict, VerdictLabel

if TYPE_CHECKING:
    from atlas.retrieval.loop import LoopResult


class NoveltyVerdict(str, Enum):
    PRIOR_ART_FOUND = "PRIOR_ART_FOUND"
    PARTIALLY_COVERED = "PARTIALLY_COVERED"
    NO_PRIOR_ART_FOUND_IN_SCOPE = "NO_PRIOR_ART_FOUND_IN_SCOPE"


class ReportRenderError(Exception):
    """A report claim was about to be rendered without a backing span ID."""


@dataclass(frozen=True, slots=True)
class ScopeStatement:
    corpora: tuple[str, ...]
    date_cap: str | None
    queries: tuple[str, ...]
    iterations_run: int
    stop_reason: str  # "SATURATION" | "BUDGET"
    candidate_count: int = 0

    def render(self) -> str:
        stop_desc = (
            f"search saturated after {self.iterations_run} round(s)"
            if self.stop_reason == "SATURATION"
            else f"hit budget cap after {self.iterations_run} round(s)"
        )
        cap = f", date-capped before {self.date_cap}" if self.date_cap else ""
        return (
            f"Searched {', '.join(self.corpora)}{cap}; "
            f"{len(self.queries)} queries run; {self.candidate_count} candidates considered; "
            f"{stop_desc}."
        )


@dataclass(frozen=True, slots=True)
class CitedSpan:
    span_id: str
    text: str
    doc_id: str
    stance: VerdictLabel | None = None
    char_start: int | None = None
    char_end: int | None = None


@dataclass(frozen=True, slots=True)
class RejectedClaim:
    claim: Claim
    reason: str
    best_grounding_score: float


@dataclass(frozen=True, slots=True)
class AtomReport:
    claim: Claim
    verdict: NoveltyVerdict
    cited_spans: tuple[CitedSpan, ...]
    scope: ScopeStatement
    grounding_span: CitedSpan | None = None


@dataclass(frozen=True, slots=True)
class NoveltyReport:
    mission_id: str
    atoms: tuple[AtomReport, ...]
    rejected_claims: tuple[RejectedClaim, ...] = ()

    def render_markdown(self) -> str:
        lines = ["# Novelty Report", "", "## Executive verdict table", ""]
        lines += ["| Atom | Verdict | Grounding |", "|---|---|---|"]
        for a in self.atoms:
            grounding = a.grounding_span.span_id if a.grounding_span else "missing"
            lines.append(f"| {a.claim.atom_text} | {a.verdict.value} | {grounding} |")
        lines.append("")

        if self.rejected_claims:
            lines.append("## Rejected extracted claims")
            lines.append("")
            lines.append("| Extracted claim | Reason | Best grounding score |")
            lines.append("|---|---|---:|")
            for rejected in self.rejected_claims:
                lines.append(
                    f"| {rejected.claim.atom_text} | {rejected.reason} | "
                    f"{rejected.best_grounding_score:.3f} |"
                )
            lines.append("")

        for a in self.atoms:
            lines.append(f"## {a.claim.atom_text}")
            lines.append(f"**Verdict:** {a.verdict.value}")
            lines.append("")
            if a.grounding_span:
                loc = ""
                if a.grounding_span.char_start is not None and a.grounding_span.char_end is not None:
                    loc = f" chars {a.grounding_span.char_start}-{a.grounding_span.char_end}"
                lines.append(
                    f"**Grounded proposal span:** `{a.grounding_span.span_id}`{loc}: "
                    f'"{a.grounding_span.text}"'
                )
                lines.append("")
            if a.cited_spans:
                lines.append("**Verified evidence table:**")
                lines.append("")
                lines.append("| Stance | Span | Source | Quote |")
                lines.append("|---|---|---|---|")
                for s in a.cited_spans:
                    stance = s.stance.value if s.stance else "EVIDENCE"
                    lines.append(f'| {stance} | `{s.span_id}` | {s.doc_id} | "{s.text}" |')
                lines.append("")
            lines.append(f"**Scope:** {a.scope.render()}")
            lines.append("")

        lines.append("## Appendix — claim to span map")
        for a in self.atoms:
            span_ids = ", ".join(s.span_id for s in a.cited_spans) or "(none — out of scope)"
            lines.append(f"- {a.claim.claim_id}: {span_ids}")
        return "\n".join(lines)


def determine_verdict(verdicts: list[Verdict], gated_span_ids: set[str]) -> NoveltyVerdict:
    """Map Reviewer verdicts to §6.1's vocabulary. Only verdicts on
    gate-passed spans count — an ungated span can never carry a claim into
    the report (Law 1)."""
    entails = [v for v in verdicts if v.label is VerdictLabel.ENTAILS and v.span_id in gated_span_ids]
    contradicts = [
        v for v in verdicts if v.label is VerdictLabel.CONTRADICTS and v.span_id in gated_span_ids
    ]
    if entails and contradicts:
        return NoveltyVerdict.PARTIALLY_COVERED
    if entails:
        return NoveltyVerdict.PRIOR_ART_FOUND
    if contradicts:
        return NoveltyVerdict.PARTIALLY_COVERED
    return NoveltyVerdict.NO_PRIOR_ART_FOUND_IN_SCOPE


def build_atom_report(
    claim: Claim,
    verdicts: list[Verdict],
    gated_span_ids: set[str],
    spans_by_id: dict[str, SourceSpan],
    loop_result: LoopResult,
    queries: list[str],
    date_cap: str | None = None,
    grounding_span: SourceSpan | None = None,
) -> AtomReport:
    verdict = determine_verdict(verdicts, gated_span_ids)

    cited: list[CitedSpan] = []
    if verdict is not NoveltyVerdict.NO_PRIOR_ART_FOUND_IN_SCOPE:
        for v in verdicts:
            if v.label in (VerdictLabel.ENTAILS, VerdictLabel.CONTRADICTS) and v.span_id in gated_span_ids:
                span = spans_by_id.get(v.span_id)
                if span is None:
                    raise ReportRenderError(
                        f"claim {claim.claim_id}: verdict cites span {v.span_id!r} "
                        "with no backing SourceSpan — cannot render"
                    )
                cited.append(
                    CitedSpan(
                        span_id=span.span_id,
                        text=span.text,
                        doc_id=span.doc_id,
                        stance=v.label,
                        char_start=span.location.char_start,
                        char_end=span.location.char_end,
                    )
                )
        if not cited:
            raise ReportRenderError(
                f"claim {claim.claim_id}: verdict {verdict.value} has no cited spans"
            )

    scope = ScopeStatement(
        corpora=("arxiv", "semantic_scholar"),
        date_cap=date_cap,
        queries=tuple(queries),
        iterations_run=loop_result.iterations_run,
        stop_reason=loop_result.stop_reason,
        candidate_count=len(loop_result.candidates),
    )
    grounded = None
    if grounding_span is not None:
        grounded = CitedSpan(
            span_id=grounding_span.span_id,
            text=grounding_span.text,
            doc_id=grounding_span.doc_id,
            stance=None,
            char_start=grounding_span.location.char_start,
            char_end=grounding_span.location.char_end,
        )
    return AtomReport(
        claim=claim,
        verdict=verdict,
        cited_spans=tuple(cited),
        scope=scope,
        grounding_span=grounded,
    )
