# Atlas

Atlas is a stateful autonomous research engine: idea in, scoped literature
review, research-project state, workflow DAG, paper-replication plan,
experiment registry and publishable artifact pack out. The current codebase is
intentionally infrastructure-heavy: typed workflows, registries, relational
experiment tracking, local artifact stores, benchmark suites, dashboards,
replication reports and deterministic demo packs.

Its core rule is that each subsystem uses its natural data structure instead of
forcing everything into one fashionable shape: project lifecycle is a state
machine, orchestration is a DAG, retrieval uses provider results plus a local
index, experiments and metrics are relational tables, and graphs are reserved
for citations, dependencies and workflows.

## Latest reproducible demo

Generated artifacts live in `bench/results/public_demo/`.

| Check | Result | Artifact |
|---|---:|---|
| End-to-end workflow | `SUCCEEDED` | `bench/results/public_demo/workflow_report.md` |
| Workflow nodes | 6/6 succeeded | `bench/results/public_demo/workflow_status.svg` |
| Candidates → knowledge items | 5 → 5 | `bench/results/public_demo/workflow_summary.json` |
| Knowledge coverage bar | 1.000 / 1.000 | content-addressed `final_state.json` |
| Run dashboard | generated | `bench/results/public_demo/atlas-dashboard.html` |
| Social/GitHub copy | generated | `bench/results/public_demo/social_posts.md` |
| Paper replication demo | 2/2 metrics reproduced | `bench/results/replication_demo/replication_report.md` |

```bash
PYTHONPATH=src:. .venv/bin/python -m bench.public_demo
```

## Measured results

| Measured component | Result | Interpretation |
|---|---:|---|
| 5,000 deterministic missions | 1.000 accuracy, 0 crashes | kernel/state/gate logic holds at scale |
| Live novelty set (16) | precision 1.000, recall 0.125 | failure is retrieval recall, not fabricated prior art |
| Oracle query + citation drill (37) | 30/37 strict recall | graph expansion fixes old-seminal retrieval |
| Real canonicalizer → drill (37) | **18/37 = 0.486** | current end-to-end retrieval number to beat |
| Claim extraction (12 excerpts) | recall 0.944, grounding 0.838 | usable; alias polarity remains a measured weakness |
| Stage01–04 exact-id strict@20 | 0.900 point-in-time | still below the strict ≥0.95 bar |
| Stage01–04 title-equivalent any@20 | **0.968 point-in-time** | clears the prior-art retention bar after identifier-loss correction |
| Live no-key provider smoke | 9/9 calls OK | arXiv + OpenAlex + Crossref fallback stack works on real APIs |
| Live recent-paper scan | 11 in-window pool → 2 relevant fresh papers | `atlas recent` frontier mode (server-side windowed), not a prior-art verdict |
| Live no-key workflow | `SUCCEEDED`, 9 candidates → 9 knowledge items | real arXiv + OpenAlex + Crossref through the workflow DAG |
| Paper replication demo | BLEU Δ -0.3000, perplexity Δ +0.0500, both reproduced | paper contract → experiment DAG → relational registry → report |

### Retrieval upgrades — before / after (`bench/results/stage1_upgraded/`)

Seven retrieval upgrades (server-side date caps, cross-provider identity keys,
citation snowballing as a standard channel, hybrid rank fusion, grounded
canonicalization, a local semantic index, and a 2×2 benchmark split) were run
against the preserved baseline on the same point-in-time title-equivalent
strict@20 metric:

| Set | strict@20 | reading |
|---|---:|---|
| baseline (base37) | 29/37 = 0.784 | measured interleave ranker |
| upgraded (base37) | 27/37 = 0.730 | run during a full Semantic Scholar outage |
| upgraded (extension, harder 2×2) | 12/13 = 0.923 | purpose-built recent/coined set |

The upgrades cleanly **rescue 6 hard cases** the baseline missed or buried
(`nerf` miss→20, `gnn` 53→4, `constitutional_ai` miss→16, `instruction_tuning`
38→5, `self_consistency` miss→1, `mixture_of_depths` miss→1) while losing 8 easy
`old/*` cases whose seminal predates its own coined name — a bounded failure
mode that needs the citation channel, which was down (S2 dead all run) during
this sweep. This is reported as-is, not laundered into a win. See the full
per-concept ledger in
[`bench/results/stage1_upgraded/stage1_upgraded_report.md`](bench/results/stage1_upgraded/stage1_upgraded_report.md).

The retention result is intentionally split. Exact-ID strict scoring measures
identifier linkage and still fails the pre-registered ≥0.95@20 bar. The
title-equivalent any-acceptable view measures whether the same real prior-art
paper was retrieved even when S2/OpenAlex/Crossref metadata lacks an arXiv ID;
that view clears the bar. This distinction is the point: Atlas reports the
system boundary instead of laundering metadata failures into success.

It decomposes a proposal, grounds each extracted claim to an exact proposal span
with offsets, retrieves literature through a concept ladder and citation graph,
keeps a high-recall candidate frontier, checks evidence with isolated entailment
/ contradiction review, renders deterministic per-claim evidence tables, builds
a human-approved research tree, and runs pre-registered experiments through
smoke, baseline and budget gates. Every citation is a stored span ID and every
reported number is tied to a run ID.

## CLI

```bash
atlas propose proposal.md
atlas find "description of an idea"
atlas recent "retrieval augmented generation" --days 365 --out-dir bench/results/recent_papers
atlas tree <mission-id>
atlas approve <mission-id> --branch <branch-id>
atlas register-spec experiment.json
atlas run <mission-id> --budget 40 --workspace ./experiments
atlas eval retronovelty-results.json
atlas log <mission-id>
atlas status
atlas architecture
atlas workflow-run "graph neural network retrieval" --config configs/atlas.offline.toml
atlas dashboard --data-dir .atlas --output atlas-dashboard.html
atlas eval-suite suite.json predictions.json
atlas replicate examples/replication/mini_transformer.md --observed examples/replication/mini_transformer_observed.json --out-dir bench/results/replication_demo
```

Atlas never reports “novel.” Its negative verdict is
`NO_PRIOR_ART_FOUND_IN_SCOPE`, accompanied by the actual search scope and stop
condition. Model-extracted claims that do not ground to the proposal are shown
as extraction rejections instead of being treated as real claims with missing
prior art.

For current-awareness, Atlas also supports recent-literature discovery. That is
not a novelty verdict: `atlas recent` uses no-key arXiv/OpenAlex/Crossref
retrieval, a recency window, provider receipts and a query-relevance gate to
surface fresh papers worth reading.

## Architecture

Atlas now has a load-bearing research-OS spine around the original stage code:

```text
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

- `core/`: typed subsystem contracts, PyTorch-style registries, Hydra-style
  hierarchical config, MLflow/W&B-style local experiment tracking, content
  addressed artifact store.
- `project.py`: central immutable `ResearchProject` state machine for idea →
  literature review → planning → execution → evaluation → report.
- `kernel/`: immutable objects, SQLite WAL store, evidence gate, event stream,
  state machines, derived beliefs and memory tiers. No LLM calls.
- `workflow/`: LangGraph-style explicit workflow DAG with dependencies,
  retries, checkpoints, node metrics and trace artifacts.
- `programs/`: DSPy-style declarative signatures, modules, examples, traces
  and objective program selection.
- `claims/`: atomic claim extraction plus quote/offset proposal grounding.
- `retrieval/`: plugin retriever registry, canonical ladder, cached arXiv/S2
  clients, SPECTER + graph/age ranking, clustering, citation drilling and
  saturation/budget stop rules.
- `index/`: local vector/lexical index boundary for semantic retrieval without
  making the whole knowledge layer a graph.
- `ingest/`: LlamaIndex-style separation of parsing, chunking, indexing,
  local lexical search and SourceSpan conversion.
- `agents/`: replaceable judgment behind one lazy LiteLLM boundary, including
  high-recall relevance filtering, stance review and evidence-lineage roles.
- `tree/`: deterministic branch planning, explicit human approval, novelty and
  final reports.
- `execution/`: specs, restricted criteria interpreter, smoke/baseline gates,
  Docker and Modal runner interfaces, local/Ray task backend contracts, budget
  kill-switch and evidence write-back.
- `experiments/`: dependency DAGs, ablation planning, compute budgeting,
  bootstrap statistics and a SQLite-backed experiment/metric registry.
- `replication/`: paper contract extraction, replication planning, metric
  comparison, deviation analysis and report/artifact generation.
- `reporting/`: project-level research reports from the state machine and
  relational registry.
- `eval/`: contamination-aware RetroNovelty schemas, OpenAI-Evals/OpenCompass
  style benchmark suites, objective metrics and pre-registered bars.
- `dashboard.py`: local dashboard/run comparison output from tracked metrics.
- `research_module.py`: PyTorch-Lightning-style separation of research code
  from trainer/infrastructure loops.

See [the architecture spine](docs/architecture.md) for the strict mapping to
OpenAI Evals, LangGraph, DSPy, MLflow, W&B, Ray, Hydra, PyTorch Lightning,
OpenCompass and LlamaIndex ideas.

## Verification

```bash
uv sync --extra dev
uv run pytest -q
```

The suite is offline and mocks model/network judgment. Live benchmark artifacts
and their chronological interpretation are preserved under `bench/`; see
`docs/results.md`, `bench/results/stage1_publishable/`,
`bench/results/provider_smoke/`, `bench/STAGE1-4_REPORT.md` and
`bench/STAGE1_FILTER_REPORT.md`.

Showcase commands:

```bash
PYTHONPATH=src:. .venv/bin/python -m bench.stage1_publishable
PYTHONPATH=src:. .venv/bin/python -m bench.provider_smoke --max-results 5
PYTHONPATH=src:. .venv/bin/python -m bench.public_demo
PYTHONPATH=src:. .venv/bin/python -m atlas.cli recent "retrieval augmented generation" --days 365 --out-dir bench/results/recent_papers
PYTHONPATH=src:. .venv/bin/python -m atlas.cli replicate examples/replication/mini_transformer.md --observed examples/replication/mini_transformer_observed.json --out-dir bench/results/replication_demo
```

See [the executable laws](docs/laws.md), [threat model](docs/threat_model.md),
[results summary](docs/results.md), and
[project structure](docs/project_structure.md).

## Quant bridge

Pre-registered criteria are out-of-sample rules declared before a backtest;
plausibility bounds are fat-finger/look-ahead checks; calibration is signal
probability calibration; the evidence gate is point-in-time data discipline;
and scope-honest verdicts refuse to claim alpha beyond the tested regime.
