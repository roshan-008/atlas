"""The evidence gate (§3.3).

gate() checks three things, in order, and nothing else:
  1. every cited span ID exists in the store
  2. every span is provenance-traced to this mission (entered via a logged
     retrieval or write-back event — closes the citation-laundering door)
  3. the claim has ≥1 citation

No relevance float, no magic 0.3. Relevance is the Reviewer's entailment
verdict (§5), measured not assumed. Rejections are events, retry-capped at 2,
fed to the agent scorecard.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from atlas.kernel.event_store import EventStore
from atlas.kernel.objects import Claim, Evidence, GateRejectReason, SourceSpan
from atlas.kernel.provenance import make_provenance
from atlas.kernel.store import Store

MAX_GATE_RETRIES = 2


class RetryCapExceeded(Exception):
    """A claim has been rejected by the gate MAX_GATE_RETRIES times (§3.3)."""

    def __init__(self, claim_id: str, rejection_count: int):
        self.claim_id = claim_id
        self.rejection_count = rejection_count
        super().__init__(
            f"claim {claim_id!r} rejected {rejection_count} times "
            f"(cap={MAX_GATE_RETRIES}) — mark UNESTABLISHED"
        )


@dataclass(frozen=True, slots=True)
class GateResult:
    passed: bool
    reason: GateRejectReason | None
    span_ids: tuple[str, ...]


def gate(
    claim: Claim,
    cited: list[str],
    store: Store,
    traced_span_ids: set[str],
) -> GateResult:
    """Pure structural check (§3.3). No LLM. No I/O beyond `store.get` lookups.

    `traced_span_ids` is the set of span IDs that entered `claim.mission_id`
    via a logged retrieval or write-back event — supplied by the caller
    (FactStore.traced_span_ids) so this stays a pure kernel check.
    """
    span_ids = tuple(cited)
    if len(span_ids) == 0:
        return GateResult(False, GateRejectReason.UNGROUNDED, span_ids)

    for span_id in span_ids:
        obj = store.get(span_id)
        if obj is None or not isinstance(obj, SourceSpan):
            return GateResult(False, GateRejectReason.MISSING, span_ids)

    for span_id in span_ids:
        if span_id not in traced_span_ids:
            return GateResult(False, GateRejectReason.UNTRACED, span_ids)

    return GateResult(True, None, span_ids)


class FactStore:
    """Wires gate() to the event log: provenance tracing, rejection events,
    the agent scorecard feed, and the retry cap."""

    def __init__(self, store: Store, events: EventStore):
        self._store = store
        self._events = events

    def record_span_traced(self, mission_id: str, span_id: str, source: str = "retrieval") -> None:
        """Log that a span entered a mission via retrieval or write-back (§3.2)."""
        event_type = "SpanWrittenBack" if source == "writeback" else "SpanRetrieved"
        self._events.append(mission_id, event_type, {"span_id": span_id})

    def traced_span_ids(self, mission_id: str) -> set[str]:
        ids: set[str] = set()
        for e in self._events.read_mission(mission_id):
            if e.event_type in ("SpanRetrieved", "SpanWrittenBack"):
                sid = e.payload.get("span_id")
                if sid:
                    ids.add(sid)
        return ids

    def rejection_count(self, mission_id: str, claim_id: str) -> int:
        return sum(
            1
            for e in self._events.read_by_type(mission_id, "GateRejected")
            if e.payload.get("claim_id") == claim_id
        )

    def submit_claim(self, claim: Claim, cited: list[str], agent: str) -> Evidence:
        """Run the gate, log GateRejected on failure, persist an Evidence
        object either way, and raise RetryCapExceeded once a claim has been
        rejected MAX_GATE_RETRIES times."""
        traced = self.traced_span_ids(claim.mission_id)
        result = gate(claim, cited, self._store, traced)

        if not result.passed:
            self._events.append(
                claim.mission_id,
                "GateRejected",
                {"agent": agent, "claim_id": claim.claim_id, "reason": result.reason.value},
            )
            count = self.rejection_count(claim.mission_id, claim.claim_id)
            if count >= MAX_GATE_RETRIES:
                raise RetryCapExceeded(claim.claim_id, count)

        evidence = Evidence(
            evidence_id=f"ev_{uuid.uuid4().hex[:16]}",
            claim_id=claim.claim_id,
            span_ids=result.span_ids,
            gate_passed=result.passed,
            provenance=make_provenance("system"),
            reject_reason=result.reason,
        )
        self._store.put(evidence)
        return evidence
