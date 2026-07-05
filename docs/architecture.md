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

## Natural data structures, not graph cosplay

Atlas deliberately does **not** make everything a graph. Each layer uses the
data structure that matches the job:

| Component | Natural representation | Atlas implementation |
| --- | --- | --- |
| Research project lifecycle | State machine | `atlas.project.ResearchProject` |
| Research workflow | DAG | `atlas.workflow.engine`, `atlas.experiments.dag` |
| Conversation / event history | Sequence | kernel event streams and project events |
| Paper text | Document + spans | `atlas.ingest`, `atlas.claims`, `atlas.replication.extract` |
| Embeddings / semantic lookup | Vector or lexical index | `atlas.index`, ingest search boundaries |
| Experiment logs | Relational tables | `atlas.experiments.registry` SQLite tables |
| Configuration | Tree | `atlas.core.config`, `configs/*.toml` |
| Execution queue | Queue / task backend | `atlas.execution.tasks` |
| Paper knowledge | Citation graph only where relationships matter | retrieval citation drill + dependency graphs |
| Benchmark results | Dataset + table | `atlas.eval.harness`, `bench/results/` |

The three graph-like structures that remain load-bearing are citation networks,
workflow DAGs and experiment/dependency DAGs. Metrics, runs and benchmark
results stay tabular because they are easier to query, compare and reproduce
that way.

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
| Research-platform pattern | `atlas.project`, `atlas.replication` and `atlas.experiments` keep the central research object separate from retrievers and runners. |

## Non-negotiable properties

- Modular: every subsystem is behind a typed protocol and registry boundary.
- Typed: workflow state, configs, benchmark rows, artifacts, and run metadata are validated structures.
- Observable: every run logs metrics, events, and workflow state artifacts.
- Reproducible: a config hash, checkpoint file, params, metrics, and final artifact are recorded for every run.
- Evaluated: benchmark suites declare objective metrics and bars.
- Extensible: a retriever, evaluator, workflow node, or execution backend is added by registering a component.

## Stateful research lifecycle

The central abstraction is the research object, not a giant database graph.
`ResearchProject` evolves through a guarded lifecycle:

```text
IDEA
  ↓
LITERATURE_REVIEW
  ↓
HYPOTHESIS_PLANNING
  ↓
EXPERIMENT_DESIGN
  ↓
EXECUTION
  ↓
EVALUATION
  ↓
REPORTING
  ↓
ARCHIVED
```

Modules transform that object by applying typed events: add literature, add a
hypothesis, register an experiment, attach an artifact, remember an open
question, publish a report. Invalid lifecycle jumps are rejected, so the system
cannot quietly pretend a research idea has been evaluated before it has been
planned and executed.

## Paper replication layer

The replication subsystem turns a paper into an auditable experiment object:

1. Extract assumptions, datasets, reported metrics and implementation hints.
2. Build a dependency DAG: extract → environment → dataset → baseline →
   replication → statistics → deviation analysis → hypothesis tree.
3. Compare observed metrics against reported values with tolerance and
   confidence intervals.
4. Store runs, metrics and artifacts in a SQLite experiment registry.
5. Emit Markdown, JSON, Mermaid and SVG artifacts for publication.

The current deterministic demo lives in `bench/results/replication_demo/` and
reproduces both declared metrics for the fixture paper while preserving the
failure/deviation analysis path for harder papers.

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
- `atlas replicate paper.md --observed observed.json --out-dir bench/results/replication_demo` runs the replication path.
