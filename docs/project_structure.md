# Project structure

Atlas is organized as a research operating system. Stage scripts and benchmark
harnesses are clients of the platform; they are not the platform itself.

```text
src/atlas/
  project.py      central ResearchProject state machine and typed events
  core/          config, registries, typed contracts, experiment tracking, artifacts
  workflow/      explicit DAG engine, checkpoints, node metrics, trace artifacts
  programs/      DSPy-style signatures, modules, examples and objective selection
  kernel/        immutable objects, event store, state machines, fact store
  ingest/        parsing, chunking, indexing, source-span conversion
  index/         local semantic/lexical index contracts and implementations
  retrieval/     provider plugins, search APIs, graph drill, ranking, verification
  claims/        claim extraction and proposal grounding
  agents/        replaceable LLM judgment boundaries
  tree/          research tree planning, approval and reports
  experiments/   dependency DAGs, ablations, compute budgeting, stats, SQLite metrics
  replication/   paper contracts, replication planning, deviation analysis, reports
  reporting/     project-level report rendering
  execution/     specs, local/docker/modal/ray-style runners, budget gates
  eval/          benchmark suites, predictions, metrics and pass/fail bars
```

Supporting directories:

```text
bench/           benchmark harnesses and publishable result generators
bench/results/   preserved benchmark artifacts, reports and visuals
configs/         Hydra-style hierarchical TOML configs
docs/            architecture, laws, threat model, results and project structure
tests/           offline tests for workflow, retrieval, evals, laws and demos
```

## Design lineage

Atlas adopts infrastructure ideas rather than copying project code.

| Reference family | Adopted idea | Atlas location |
|---|---|---|
| OpenAI Evals / OpenCompass | dataset-driven evals with explicit bars | `atlas.eval.harness`, `bench/` |
| LangGraph | explicit stateful workflow graphs | `atlas.workflow.engine` |
| DSPy | declarative programs optimized by metrics | `atlas.programs` |
| MLflow / Weights & Biases | run tracking, metrics, artifacts, comparisons | `atlas.core.experiments`, `atlas.dashboard` |
| Hydra | hierarchical reproducible configs | `atlas.core.config`, `configs/` |
| PyTorch registries | replaceable components by name/factory | `atlas.core.registry`, `atlas.retrieval.providers` |
| LlamaIndex | ingestion as parsing/chunking/indexing contracts | `atlas.ingest` |
| Ray | task backend boundary for future distribution | `atlas.execution.tasks` |
| PyTorch Lightning | research logic separated from trainer/runtime | `atlas.research_module` |
| Research OS platforms | central state object plus independent engines | `atlas.project`, `atlas.replication`, `atlas.experiments` |

## Natural storage choices

Atlas stays layered without turning every layer into a graph:

- Lifecycle state: `ResearchProject` state machine.
- Workflow orchestration: typed DAGs.
- Retrieval: provider records plus local semantic/lexical indexes.
- Experiments and metrics: SQLite relational tables with JSONL mirrors.
- Graphs: citation networks, dependency graphs and workflow graphs only.

## Engineering rules

- Every subsystem has a typed boundary.
- Every workflow run emits metrics and artifacts.
- Every benchmark has a reproducible command.
- Every public number points to a stored artifact.
- Provider failures are reported as data, not hidden.
- “No prior art found” is always scoped to the actual search boundary.
