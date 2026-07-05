# Atlas architecture spine

Atlas is structured as a research operating system, not as a pile of stage
scripts. The user-facing API, CLI, or future UI all enter through the same
platform facade and run an explicit workflow graph.

```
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
```

## What was adopted from mature infrastructure projects

| Reference | Atlas implementation |
| --- | --- |
| OpenAI Evals / OpenCompass | `atlas.eval.harness` stores benchmark cases, predictions, metrics, and pass/fail bars as data. |
| LangGraph | `atlas.workflow.engine` executes an explicit typed DAG with dependencies, retries, node outputs, and checkpoints. |
| DSPy | `atlas.programs` declares signatures, modules, examples, traces, and objective program selection. |
| MLflow / W&B | `atlas.core.experiments` records runs, params, metrics, tags, comparisons, and artifacts locally. |
| Hydra | `atlas.core.config` loads hierarchical TOML/JSON configs with `extends`, env interpolation, and dot overrides. |
| PyTorch registries | `atlas.core.registry` and retrieval registries expose replaceable components by name/factory. |
| LlamaIndex | `atlas.ingest.index` separates parsing, chunking, indexing, search, and SourceSpan conversion. |
| Ray | `atlas.execution.tasks` provides local and optional Ray task backends behind the same TaskBackend contract. |
| PyTorch Lightning | `atlas.research_module` separates research module logic from trainer/infrastructure loops. |

## Non-negotiable properties

- Modular: every subsystem is behind a typed protocol and registry boundary.
- Typed: workflow state, configs, benchmark rows, artifacts, and run metadata are validated structures.
- Observable: every run logs metrics, events, and workflow state artifacts.
- Reproducible: a config hash, checkpoint file, params, metrics, and final artifact are recorded for every run.
- Evaluated: benchmark suites declare objective metrics and bars.
- Extensible: a retriever, evaluator, workflow node, or execution backend is added by registering a component.

## Default workflow

1. `intake` normalizes API/CLI/UI input.
2. `retrieval` calls configured retriever plugins.
3. `knowledge` builds typed knowledge items and graph state.
4. `execution` optionally runs pre-registered experiment specs.
5. `evaluation` scores objective metrics and bars.
6. `artifact_publish` stores the final state in the artifact store.

Existing Stage 1–8 code can continue to run, but the platform spine is now the
load-bearing architecture. The stage code should be treated as one client of
these engines, not the other way around.

## Operability

- `atlas architecture` prints the platform architecture and Mermaid workflow.
- `atlas workflow-run "query"` runs the explicit workflow and records a tracked run.
- `atlas dashboard --data-dir .atlas` writes a local dashboard from run metrics.
- `atlas eval-suite suite.json predictions.json` scores dataset-driven benchmark files.
