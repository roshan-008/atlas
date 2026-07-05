"""The Orchestrator: deterministic stage state machine, Stages 1-4 (§1).

Deterministic protocol code, not an LLM — it walks stages, drives the
evidence gate, and persists objects; judgment lives entirely in agents/.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from atlas.agents.proposer import decompose
from atlas.agents.reviewer import review_high_recall_pipeline
from atlas.claims.extract import ground_claim
from atlas.execution.engine import execute_mission
from atlas.execution.runner import Runner
from atlas.ingest.proposal_reader import read_proposal
from atlas.ingest.spanner import spanify
from atlas.kernel.event_store import EventStore
from atlas.kernel.fact_store import FactStore, RetryCapExceeded
from atlas.kernel.objects import ClaimStatus, Mission, MissionStatus, RunResult, SourceSpan
from atlas.kernel.provenance import make_provenance
from atlas.kernel.state_machine import transition
from atlas.kernel.store import Store
from atlas.tree.report import AtomReport, NoveltyReport, RejectedClaim, build_atom_report
from atlas.tree.planner import approve_tree, build_tree
from atlas.tree.schema import ResearchTree


def _default_research_claim(*args, **kwargs):
    from atlas.agents.researcher import research_claim

    return research_claim(*args, **kwargs)


@dataclass(frozen=True, slots=True)
class MissionArtifacts:
    mission: Mission
    report: NoveltyReport


def run_tree(mission_id: str, store: Store, events: EventStore) -> ResearchTree:
    """Stage 5: deterministically derive hypotheses from persisted claims."""
    return build_tree(store, events, mission_id)


def run_approve(
    mission_id: str,
    store: Store,
    events: EventStore,
    branch_ids: set[str] | None = None,
) -> ResearchTree:
    """Stage 6: record the explicit human approval boundary."""
    return approve_tree(store, events, mission_id, branch_ids)


def run_execution(
    mission_id: str,
    store: Store,
    fact_store: FactStore,
    events: EventStore,
    runner: Runner,
    workspace: Path,
    *,
    mission_budget_usd: float,
) -> list[RunResult]:
    """Stages 7–8: execute approved specs and resolve through evidence."""
    return execute_mission(
        mission_id,
        store,
        fact_store,
        events,
        runner,
        workspace,
        mission_budget_usd=mission_budget_usd,
    )


def run_propose(
    proposal_path: str,
    store: Store,
    fact_store: FactStore,
    events: EventStore,
    *,
    date_cap: str | None = None,
    decompose_fn: Callable | None = None,
    research_fn: Callable | None = None,
    review_fn: Callable | None = None,
) -> MissionArtifacts:
    """Stages 1-4: proposal -> novelty report.

    The three agent stages are injectable (Law 5: agents are replaceable
    behind their interface) so benchmarks can supply capped/deterministic
    variants without patching module internals. Defaults resolve to the live
    module-level agents *at call time* (so unittest.mock.patch still works).
    """
    decompose_fn = decompose_fn or decompose
    research_fn = research_fn or _default_research_claim
    review_fn = review_fn or review_high_recall_pipeline
    mission_id = f"mission_{uuid.uuid4().hex[:12]}"
    proposal_text = read_proposal(proposal_path)

    mission = Mission(
        mission_id=mission_id,
        proposal_text=proposal_text,
        status=MissionStatus.INTAKE,
        provenance=make_provenance("system", inputs=proposal_text),
    )
    store.put(mission)
    proposal_spans = spanify(proposal_text, mission_id, doc_type="proposal")
    proposal_spans_by_id = {span.span_id: span for span in proposal_spans}
    for span in proposal_spans:
        store.put(span)
        fact_store.record_span_traced(mission_id, span.span_id, source="proposal")

    # Stage 1: INTAKE — proposal -> atomic claims -> exact proposal-span grounding.
    # Ungrounded model-extracted atoms are rejected here, before retrieval, so the
    # report never says "no evidence found" for a claim the proposal never made.
    raw_claims = decompose_fn(proposal_text, mission_id)
    claims = []
    rejected_claims: list[RejectedClaim] = []
    grounding_by_claim: dict[str, SourceSpan] = {}
    for c in raw_claims:
        match = ground_claim(c.atom_text, proposal_spans)
        if match.span_id is None:
            store.put(c)
            transition(
                c.claim_id, mission_id, ClaimStatus.PROPOSED, ClaimStatus.GATED,
                events, reason="claim extraction failed proposal-span grounding",
            )
            transition(
                c.claim_id, mission_id, ClaimStatus.GATED, ClaimStatus.UNESTABLISHED,
                events, reason="no exact supporting proposal span found",
            )
            rejected_claims.append(
                RejectedClaim(
                    claim=c,
                    reason="no exact supporting proposal span found",
                    best_grounding_score=match.score,
                )
            )
            continue
        grounded = replace(
            c,
            cited_span_ids=tuple(dict.fromkeys((*c.cited_span_ids, match.span_id))),
        )
        store.put(grounded)
        claims.append(grounded)
        grounding_by_claim[grounded.claim_id] = proposal_spans_by_id[match.span_id]

    transition(
        mission_id, mission_id, MissionStatus.INTAKE, MissionStatus.SEARCHED,
        events,
        reason=(
            f"decomposed into {len(raw_claims)} atoms; "
            f"{len(claims)} grounded, {len(rejected_claims)} rejected"
        ),
    )

    atom_reports: list[AtomReport] = []
    for claim in claims:
        # Stage 2: RETRIEVAL — concept ladder + contract-expand-drill loop
        research_result = research_fn(claim, store, fact_store)

        # Stage 3: VERIFICATION — isolated, stance-blind Reviewer checklist
        verdicts = review_fn(list(research_result.atom_span_pairs), mission_id)
        for v in verdicts:
            store.put(v)

        cited_span_ids = [span_id for _, span_id, _ in research_result.atom_span_pairs]
        try:
            evidence = fact_store.submit_claim(claim, cited_span_ids, agent="researcher")
        except RetryCapExceeded:
            transition(
                claim.claim_id, mission_id, ClaimStatus.PROPOSED, ClaimStatus.GATED,
                events, reason="gate retry cap exceeded",
            )
            transition(
                claim.claim_id, mission_id, ClaimStatus.GATED, ClaimStatus.UNESTABLISHED,
                events, reason="gate retry cap exceeded",
            )
            continue

        transition(
            claim.claim_id, mission_id, ClaimStatus.PROPOSED, ClaimStatus.GATED,
            events, reason="evidence gate ran",
        )
        resolved = ClaimStatus.VERIFIED if evidence.gate_passed else ClaimStatus.UNESTABLISHED
        transition(
            claim.claim_id, mission_id, ClaimStatus.GATED, resolved,
            events, reason="gate result resolved",
        )

        gated_span_ids = set(evidence.span_ids) if evidence.gate_passed else set()
        spans_by_id: dict[str, SourceSpan] = {}
        for span_id in gated_span_ids:
            span = store.get(span_id)
            if isinstance(span, SourceSpan):
                spans_by_id[span_id] = span

        atom_reports.append(
            build_atom_report(
                claim,
                verdicts,
                gated_span_ids,
                spans_by_id,
                research_result.loop_result,
                queries=list(research_result.queries),
                date_cap=date_cap,
                grounding_span=grounding_by_claim.get(claim.claim_id),
            )
        )

    # Stage 3 -> 4: REVIEWED -> REPORTED
    transition(
        mission_id, mission_id, MissionStatus.SEARCHED, MissionStatus.REVIEWED,
        events, reason="all claims researched and reviewed",
    )

    report = NoveltyReport(
        mission_id=mission_id,
        atoms=tuple(atom_reports),
        rejected_claims=tuple(rejected_claims),
    )

    transition(
        mission_id, mission_id, MissionStatus.REVIEWED, MissionStatus.REPORTED,
        events, reason="novelty report rendered",
    )

    return MissionArtifacts(mission=mission, report=report)
