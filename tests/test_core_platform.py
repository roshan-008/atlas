import json

import pytest

from atlas.core.artifacts import FileArtifactStore
from atlas.core.config import config_hash, load_config
from atlas.core.experiments import FileExperimentTracker
from atlas.core.registry import ComponentInfo, Registry
from atlas.dashboard import write_dashboard
from atlas.eval.harness import BenchmarkCase, BenchmarkSuite, Prediction
from atlas.execution.tasks import LocalTaskBackend, TaskSpec
from atlas.ingest.index import IngestionPipeline
from atlas.platform import create_platform
from atlas.programs.core import ConstantModule, Example, FieldSpec, Program, Signature, exact_match_metric, optimize_program
from atlas.retrieval.search import Candidate
from atlas.workflow.engine import NodeSpec, WorkflowContext, WorkflowEngine, WorkflowSpec, WorkflowStatus


def test_registry_builds_registered_component():
    registry = Registry[str]("model")
    registry.register(
        ComponentInfo(name="tiny", kind="model", aliases=("t",), version="1"),
        lambda suffix="": "built" + suffix,
        default_kwargs={"suffix": "!"},
    )

    assert registry.names() == ("tiny",)
    assert registry.build("t") == "built!"


def test_hierarchical_config_extends_and_dot_override(tmp_path):
    base = tmp_path / "base.toml"
    child = tmp_path / "child.toml"
    base.write_text(
        """
profile = "base"
[retrieval]
max_results = 5
providers = ["arxiv"]
""",
        encoding="utf-8",
    )
    child.write_text(
        """
extends = "base.toml"
profile = "child"
""",
        encoding="utf-8",
    )

    cfg = load_config(child, overrides={"retrieval.max_results": 11})

    assert cfg.profile == "child"
    assert cfg.retrieval.providers == ("arxiv",)
    assert cfg.retrieval.max_results == 11
    assert len(config_hash(cfg)) == 64


def test_artifact_store_is_content_addressed_and_manifested(tmp_path):
    store = FileArtifactStore(tmp_path / "artifacts")

    meta = store.put_text(run_id="run1", name="reports/final.md", text="hello")

    assert meta.artifact_id.startswith("sha256:")
    assert store.read_text(meta.artifact_id) == "hello"
    assert store.get_run_ref("run1", "reports/final.md").sha256 == meta.sha256
    assert store.list_run("run1")[0].name == "reports/final.md"


def test_experiment_tracker_logs_metrics_and_compares(tmp_path):
    artifacts = FileArtifactStore(tmp_path / "artifacts")
    tracker = FileExperimentTracker(tmp_path / "runs", artifacts=artifacts)

    with tracker.run(experiment_name="atlas", config={"x": 1}, run_id="r1") as run:
        tracker.log_metric(run.run_id, "score", 0.4)
        tracker.log_artifact_json(run.run_id, "rows.json", [{"a": 1}])
    with tracker.run(experiment_name="atlas", config={"x": 2}, run_id="r2") as run:
        tracker.log_metric(run.run_id, "score", 0.9)

    ranked = tracker.compare_runs("score", experiment_name="atlas", mode="max")

    assert [run.run_id for run, _ in ranked] == ["r2", "r1"]
    assert artifacts.get_run_ref("r1", "rows.json").media_type == "application/json"


def test_workflow_engine_executes_dag_and_checkpoints(tmp_path):
    spec = WorkflowSpec(
        name="demo",
        version="1",
        nodes=(
            NodeSpec("a", "demo", "a", writes=("x",)),
            NodeSpec("b", "demo", "b", depends_on=("a",), reads=("x",), writes=("y",)),
        ),
    )

    def a(context, node, state):
        return {"x": 2, "metric:x": 2.0}

    def b(context, node, state):
        return {"y": state["x"] + 3}

    platform = create_platform(data_dir=tmp_path / "data")
    tracker = FileExperimentTracker(tmp_path / "runs", artifacts=platform.artifacts)
    tracker.start_run(experiment_name="demo", run_id="wf")
    context = WorkflowContext(
        run_id="wf",
        config=platform.config,
        artifacts=platform.artifacts,
        tracker=tracker,
        registries={},
    )
    engine = WorkflowEngine(
        spec,
        {"demo.a": a, "demo.b": b},
        checkpoint_dir=tmp_path / "checkpoints",
    )

    run = engine.run(context)

    assert run.status == WorkflowStatus.SUCCEEDED
    assert run.state["y"] == 5
    assert engine.load_checkpoint("wf").state["y"] == 5


def test_benchmark_suite_scores_bars():
    suite = BenchmarkSuite(
        name="toy",
        cases=(
            BenchmarkCase("c1", input={}, expected={"label": "yes"}),
            BenchmarkCase("c2", input={}, expected={"label": "no"}),
        ),
        metrics={"accuracy": "exact_match"},
        bars={"accuracy": 0.75},
    )

    report = suite.score(
        [
            Prediction("c1", {"label": "yes"}),
            Prediction("c2", {"label": "no"}),
        ]
    )

    assert report.passed
    assert report.metrics[0].value == 1.0


def test_platform_default_workflow_with_fake_retriever(tmp_path):
    class FakeRetriever:
        name = "fake"

        def search(self, query, *, max_results=20, client=None):
            return [{"paper_id": "p1", "title": query, "source": "fake"}]

    platform = create_platform(
        data_dir=tmp_path / "data",
        overrides={
            "retrieval.providers": ("fake",),
            "retrieval.max_results": 1,
        },
    )
    platform.registries["retriever"].register(FakeRetriever())

    run = platform.run_workflow({"query": "graph neural networks"}, run_id="wf_fake")

    assert run.status == WorkflowStatus.SUCCEEDED
    assert run.state["scores"]["candidate_count"] == 1
    assert platform.artifacts.get_run_ref("wf_fake", "final_state.json")


def test_platform_workflow_serializes_slot_candidate_objects(tmp_path):
    class FakeRetriever:
        name = "fake_candidate"

        def search(self, query, *, max_results=20, client=None):
            return [
                Candidate(
                    paper_id="p1",
                    title="Graph Neural Networks",
                    abstract="message passing over graph neighborhoods",
                    published="2017-01-01",
                    source="fake",
                    arxiv_id="1701.00001",
                )
            ]

    platform = create_platform(
        data_dir=tmp_path / "data",
        overrides={
            "retrieval.providers": ("fake_candidate",),
            "retrieval.max_results": 1,
        },
    )
    platform.registries["retriever"].register(FakeRetriever())

    run = platform.run_workflow({"query": "graph neural networks"}, run_id="wf_candidate")

    assert run.status == WorkflowStatus.SUCCEEDED
    assert run.state["candidates"][0]["title"] == "Graph Neural Networks"
    assert run.state["candidates"][0]["source"] == "fake"
    assert run.state["knowledge_items"][0]["title"] == "Graph Neural Networks"


def test_platform_workflow_dedupes_provider_overlap(tmp_path):
    class FakeRetriever:
        name = "dupe"

        def search(self, query, *, max_results=20, client=None):
            return [
                Candidate("a", "Same Paper", "abstract", "2026-01-01", "openalex", doi="10.0000/same"),
                Candidate("b", "Same Paper", "abstract", "2026-01-01", "crossref", doi="10.0000/same"),
            ]

    platform = create_platform(
        data_dir=tmp_path / "data",
        overrides={"retrieval.providers": ("dupe",)},
    )
    platform.registries["retriever"].register(FakeRetriever())

    run = platform.run_workflow({"query": "same paper"}, run_id="wf_dupe")

    assert run.status == WorkflowStatus.SUCCEEDED
    assert run.state["scores"]["candidate_count"] == 1
    assert len(run.state["knowledge_items"]) == 1


def test_declarative_program_can_be_optimized():
    sig = Signature(
        name="classify",
        inputs=(FieldSpec("text", "input text"),),
        outputs=(FieldSpec("label", "label"),),
    )
    bad = Program("bad", (ConstantModule("bad_mod", sig, {"label": "no"}),))
    good = Program("good", (ConstantModule("good_mod", sig, {"label": "yes"}),))

    best, score = optimize_program(
        bad,
        (Example({"text": "x"}, {"label": "yes"}),),
        metric=exact_match_metric("label"),
        candidates=(good,),
    )

    assert best.name == "good"
    assert score == 1.0


def test_ingestion_pipeline_indexes_and_searches(tmp_path):
    doc = tmp_path / "paper.txt"
    doc.write_text("Graph neural networks use message passing over nodes.", encoding="utf-8")
    pipeline = IngestionPipeline()

    chunks = pipeline.ingest((doc,))
    hits = pipeline.search("message passing", top_k=1)

    assert chunks[0].to_source_span().text.startswith("Graph neural")
    assert hits[0].doc_id == "paper"


def test_local_task_backend_retries_and_returns_results():
    backend = LocalTaskBackend()
    calls = {"n": 0}

    def handler(spec):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("try again")
        return {"value": spec.payload["x"] + 1}

    results = backend.submit_many((TaskSpec("t1", "inc", {"x": 2}, max_retries=1),), handler)

    assert results[0].ok
    assert results[0].output["value"] == 3
    assert results[0].attempts == 2


def test_dashboard_writer_outputs_run_table(tmp_path):
    tracker = FileExperimentTracker(tmp_path / "runs")
    with tracker.run(experiment_name="atlas", run_id="dash") as run:
        tracker.log_metric(run.run_id, "score", 0.7)

    path = write_dashboard(tracker, tmp_path / "dash.md", fmt="markdown")

    assert "dash" in path.read_text(encoding="utf-8")
