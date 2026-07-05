"""Run artifacts become spans and pass the same structural evidence gate."""

from __future__ import annotations

import json

from atlas.execution.runner import RawRun
from atlas.execution.spec import spec_hash
from atlas.ingest.spanner import spanify
from atlas.kernel.fact_store import FactStore, gate
from atlas.kernel.objects import (
    Claim,
    ClaimStatus,
    ExperimentSpec,
    RunResult,
    RunStatus,
)
from atlas.kernel.provenance import make_provenance
from atlas.kernel.store import Store


class WritebackRejected(Exception):
    pass


def writeback_run(
    mission_id: str,
    spec: ExperimentSpec,
    raw: RawRun,
    status: RunStatus,
    metric_values: dict[str, float],
    store: Store,
    fact_store: FactStore,
) -> RunResult:
    metrics_text = "\n".join(
        json.dumps({"metric": name, "value": value}, sort_keys=True)
        for name, value in sorted(metric_values.items())
    )
    documents = [(f"run:{raw.run_id}:metrics", metrics_text)]
    if raw.logs.strip():
        documents.append((f"run:{raw.run_id}:logs", raw.logs))
    documents.extend(
        (f"run:{raw.run_id}:artifact:{name}", text)
        for name, text in sorted(raw.artifacts.items())
    )
    spans = []
    for doc_id, text in documents:
        if not text.strip():
            continue
        created = spanify(text, doc_id=doc_id, doc_type="run_artifact")
        store.put_many(created)
        for span in created:
            fact_store.record_span_traced(mission_id, span.span_id, source="writeback")
        spans.extend(created)
    if not spans:
        raise WritebackRejected("run produced no addressable metrics, logs, or artifacts")

    synthetic = Claim(
        claim_id=f"run-claim:{raw.run_id}",
        mission_id=mission_id,
        atom_text=f"Run {raw.run_id} produced the recorded result",
        status=ClaimStatus.PROPOSED,
        provenance=make_provenance("system"),
    )
    span_ids = [span.span_id for span in spans]
    gate_result = gate(synthetic, span_ids, store, fact_store.traced_span_ids(mission_id))
    if not gate_result.passed:
        raise WritebackRejected(f"run artifact evidence gate rejected: {gate_result.reason}")

    result = RunResult(
        run_id=raw.run_id,
        branch_id=spec.branch_id,
        spec_hash=spec_hash(spec),
        status=status,
        provenance=make_provenance("system", inputs=spec_hash(spec)),
        metric_values=metric_values,
        artifact_span_ids=tuple(span_ids),
        cost_usd=raw.cost_usd,
    )
    store.put(result)
    return result
