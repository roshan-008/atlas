"""Top-level Atlas platform facade for API/CLI/UI callers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from atlas.core.artifacts import FileArtifactStore
from atlas.core.config import AtlasConfig, config_hash, load_config
from atlas.core.experiments import FileExperimentTracker, RunStatus
from atlas.retrieval.providers import default_registry
from atlas.workflow.defaults import (
    build_default_workflow,
    default_handlers,
    render_architecture,
    render_workflow_markdown,
)
from atlas.workflow.engine import WorkflowContext, WorkflowEngine, WorkflowRun, new_run_id


@dataclass(slots=True)
class AtlasPlatform:
    config: AtlasConfig
    artifacts: FileArtifactStore
    tracker: FileExperimentTracker
    registries: Mapping[str, Any]

    def workflow_engine(self) -> WorkflowEngine:
        spec = build_default_workflow()
        return WorkflowEngine(
            spec,
            default_handlers(),
            checkpoint_dir=self.config.data_dir / "checkpoints",
        )

    def run_workflow(
        self,
        state: Mapping[str, Any],
        *,
        run_id: str | None = None,
        experiment_name: str | None = None,
        resume: bool = False,
    ) -> WorkflowRun:
        run_id = run_id or new_run_id()
        experiment = experiment_name or self.config.tracking.experiment_name
        info = self.tracker.start_run(
            experiment_name=experiment,
            config=self.config.model_dump(mode="json"),
            config_hash=config_hash(self.config),
            run_id=run_id,
            tags={"workflow": self.config.workflow.name, "profile": self.config.profile},
        )
        try:
            context = WorkflowContext(
                run_id=info.run_id,
                config=self.config,
                artifacts=self.artifacts,
                tracker=self.tracker,
                registries=self.registries,
            )
            run = self.workflow_engine().run(context, initial_state=state, resume=resume)
            if run.status.value != "SUCCEEDED":
                self.tracker.end_run(info.run_id, RunStatus.FAILED)
            else:
                self.tracker.end_run(info.run_id, RunStatus.FINISHED)
            return run
        except Exception:
            self.tracker.end_run(info.run_id, RunStatus.FAILED)
            raise

    def describe_markdown(self) -> str:
        spec = build_default_workflow()
        lines = [
            "# Atlas Architecture",
            "",
            render_architecture(),
            "",
            render_workflow_markdown(spec),
            "",
            "## Registered component registries",
            "",
        ]
        for name, registry in sorted(self.registries.items()):
            if hasattr(registry, "names"):
                components = ", ".join(registry.names())
            elif hasattr(registry, "all"):
                components = ", ".join(item.name for item in registry.all())
            else:
                components = "custom"
            lines.append(f"- {name}: {components or '—'}")
        return "\n".join(lines)


def create_platform(
    config_path: str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    data_dir: str | Path | None = None,
) -> AtlasPlatform:
    config = load_config(config_path, overrides=overrides)
    if data_dir is not None:
        config = config.model_copy(update={"data_dir": Path(data_dir)})
    artifacts_root = config.artifacts.root
    tracking_root = config.tracking.root
    if not artifacts_root.is_absolute():
        artifacts_root = config.data_dir / artifacts_root
    if not tracking_root.is_absolute():
        tracking_root = config.data_dir / tracking_root
    artifacts = FileArtifactStore(artifacts_root)
    tracker = FileExperimentTracker(tracking_root, artifacts=artifacts)
    return AtlasPlatform(
        config=config,
        artifacts=artifacts,
        tracker=tracker,
        registries={"retriever": default_registry()},
    )
