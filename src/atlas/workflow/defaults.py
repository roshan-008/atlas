"""Default Atlas research-OS workflow and local handlers."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping

from atlas.workflow.engine import NodeSpec, WorkflowContext, WorkflowSpec


def build_default_workflow() -> WorkflowSpec:
    """API/CLI/UI -> Workflow -> Engines -> Evaluation -> Artifact Store."""

    return WorkflowSpec(
        name="atlas_research_os",
        version="1",
        nodes=(
            NodeSpec(
                name="intake",
                subsystem="api",
                action="normalize_request",
                reads=("query",),
                writes=("normalized_query",),
            ),
            NodeSpec(
                name="retrieval",
                subsystem="retrieval",
                action="retrieve",
                depends_on=("intake",),
                reads=("normalized_query",),
                writes=("candidates", "retrieval_receipts"),
                max_retries=1,
            ),
            NodeSpec(
                name="knowledge",
                subsystem="knowledge",
                action="build",
                depends_on=("retrieval",),
                reads=("candidates",),
                writes=("knowledge_items", "knowledge_graph"),
            ),
            NodeSpec(
                name="execution",
                subsystem="execution",
                action="execute",
                depends_on=("knowledge",),
                reads=("knowledge_items",),
                writes=("execution_results",),
                required=False,
            ),
            NodeSpec(
                name="evaluation",
                subsystem="evaluation",
                action="score",
                depends_on=("knowledge", "execution"),
                reads=("candidates", "knowledge_items"),
                writes=("scores", "passed_bars"),
            ),
            NodeSpec(
                name="artifact_publish",
                subsystem="artifact_store",
                action="publish",
                depends_on=("evaluation",),
                reads=("scores",),
                writes=("final_artifact_id",),
            ),
        ),
    )


def default_handlers() -> dict[str, Any]:
    return {
        "api.normalize_request": normalize_request,
        "retrieval.retrieve": retrieve,
        "knowledge.build": build_knowledge,
        "execution.execute": execute,
        "evaluation.score": score,
        "artifact_store.publish": publish_artifacts,
    }


def normalize_request(
    context: WorkflowContext,
    node: NodeSpec,
    state: dict[str, Any],
) -> Mapping[str, Any]:
    query = str(state["query"]).strip()
    if not query:
        raise ValueError("query must not be blank")
    context.emit("RequestNormalized", {"query_chars": len(query)})
    return {"normalized_query": query}


def retrieve(
    context: WorkflowContext,
    node: NodeSpec,
    state: dict[str, Any],
) -> Mapping[str, Any]:
    query = state["normalized_query"]
    registry = context.registries.get("retriever")
    candidates: list[Any] = []
    receipts: dict[str, Any] = {"providers": list(context.config.retrieval.providers)}
    if registry is not None:
        for provider in context.config.retrieval.providers:
            retriever = registry.get(provider) if hasattr(registry, "get") else registry.build(provider)
            found = retriever.search(query, max_results=context.config.retrieval.max_results)
            candidates.extend(found)
            receipts[provider] = {"count": len(found)}
    context.emit("RetrievalCompleted", {"candidate_count": len(candidates)})
    serializable = _dedupe_candidates([_candidate_to_dict(candidate) for candidate in candidates])
    return {
        "candidates": serializable,
        "retrieval_receipts": receipts,
        "metric:retrieval_candidates": float(len(serializable)),
    }


def build_knowledge(
    context: WorkflowContext,
    node: NodeSpec,
    state: dict[str, Any],
) -> Mapping[str, Any]:
    candidates = list(state["candidates"])
    items = []
    graph_nodes = []
    for index, candidate in enumerate(candidates):
        paper_id = str(candidate.get("paper_id") or candidate.get("id") or f"candidate_{index}")
        title = str(candidate.get("title") or "")
        item = {
            "knowledge_id": f"paper:{paper_id}",
            "kind": "paper",
            "title": title,
            "source": candidate.get("source"),
        }
        items.append(item)
        graph_nodes.append({"id": item["knowledge_id"], "label": title[:80], "kind": "paper"})
    graph = {"nodes": graph_nodes, "edges": []}
    context.emit("KnowledgeBuilt", {"items": len(items)})
    return {
        "knowledge_items": items,
        "knowledge_graph": graph,
        "metric:knowledge_items": float(len(items)),
    }


def execute(
    context: WorkflowContext,
    node: NodeSpec,
    state: dict[str, Any],
) -> Mapping[str, Any]:
    # Execution is intentionally optional in the default workflow. Real runners
    # plug in through the execution engine contract when a pre-registered spec
    # exists in state.
    results = []
    if "experiment_spec" in state:
        results.append({"status": "queued", "backend": context.config.execution.backend})
    context.emit("ExecutionCompleted", {"results": len(results)})
    return {"execution_results": results}


def score(
    context: WorkflowContext,
    node: NodeSpec,
    state: dict[str, Any],
) -> Mapping[str, Any]:
    candidate_count = len(state["candidates"])
    knowledge_count = len(state["knowledge_items"])
    scores = {
        "candidate_count": candidate_count,
        "knowledge_count": knowledge_count,
        "knowledge_coverage": 1.0 if candidate_count == 0 else knowledge_count / candidate_count,
    }
    failures = [
        f"{metric}={scores.get(metric, 0)} below bar {bar}"
        for metric, bar in context.config.evaluation.bars.items()
        if scores.get(metric, 0) < bar
    ]
    passed = not failures
    context.emit("EvaluationCompleted", {"passed": passed, "failures": failures})
    return {
        "scores": scores,
        "passed_bars": passed,
        "metric:knowledge_coverage": float(scores["knowledge_coverage"]),
    }


def publish_artifacts(
    context: WorkflowContext,
    node: NodeSpec,
    state: dict[str, Any],
) -> Mapping[str, Any]:
    meta = context.artifacts.put_json(
        run_id=context.run_id,
        name="final_state.json",
        payload=state,
        labels={"kind": "final_state"},
        source="workflow",
    )
    context.emit("ArtifactsPublished", {"artifact_id": meta.artifact_id})
    return {"final_artifact_id": meta.artifact_id, "artifact:final_state": meta.artifact_id}


def render_architecture() -> str:
    return """```
                API / CLI / UI
                      │
              Workflow Engine
                      │
      ┌───────────────┼───────────────┐
      ▼               ▼               ▼
 Retrieval       Knowledge       Execution
    Engine          Engine          Engine
      │               │               │
      └───────────────┼───────────────┘
                      ▼
             Evaluation Framework
                      │
                Artifact Store
```"""


def render_workflow_markdown(spec: WorkflowSpec) -> str:
    lines = [
        f"# Workflow: {spec.name} v{spec.version}",
        "",
        "| Node | Subsystem | Action | Depends on | Reads | Writes |",
        "|---|---|---|---|---|---|",
    ]
    for node in spec.nodes:
        lines.append(
            "| "
            + " | ".join(
                [
                    node.name,
                    node.subsystem,
                    node.action,
                    ", ".join(node.depends_on) or "—",
                    ", ".join(node.reads) or "—",
                    ", ".join(node.writes) or "—",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _candidate_to_dict(candidate: Any) -> dict[str, Any]:
    if is_dataclass(candidate):
        data = asdict(candidate)
    elif hasattr(candidate, "__dict__"):
        data = dict(candidate.__dict__)
    elif hasattr(candidate, "_asdict"):
        data = dict(candidate._asdict())
    elif isinstance(candidate, dict):
        data = dict(candidate)
    else:
        data = {"value": repr(candidate)}
    for key, value in list(data.items()):
        if isinstance(value, Path):
            data[key] = str(value)
    return data


def _dedupe_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for candidate in candidates:
        key = _candidate_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        out.append(candidate)
    return out


def _candidate_key(candidate: dict[str, Any]) -> str:
    for field in ("arxiv_id", "doi", "openalex_id", "paper_id"):
        value = candidate.get(field)
        if value:
            return f"{field}:{str(value).lower().removeprefix('https://doi.org/')}"
    title = str(candidate.get("title") or "").strip().lower()
    if title:
        return "title:" + " ".join(title.split())
    return "repr:" + repr(sorted(candidate.items()))
