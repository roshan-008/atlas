# Atlas results summary

This page is the public, citation-friendly summary of the current Atlas
artifacts. It reports what was measured, where the artifact lives, and what the
number does **not** prove.

## Reproducible public demo

Artifact directory: `bench/results/public_demo/`

| Metric | Value |
|---|---:|
| Workflow status | `SUCCEEDED` |
| Workflow nodes succeeded | 6/6 |
| Candidates retrieved | 5 |
| Knowledge items built | 5 |
| Knowledge coverage | 1.000 |
| Evaluation bars passed | true |

The public demo uses the real Atlas workflow engine, experiment tracker and
artifact store with a deterministic fixture retriever. That makes it safe for
CI, local demos and GitHub screenshots. Live API health is measured separately
by the provider smoke benchmark below.

Generated files:

- `workflow_report.md` — human-readable run report.
- `workflow_summary.json` — machine-readable run summary.
- `workflow_status.svg` — shareable workflow visual.
- `workflow_graph.mmd` — Mermaid workflow graph.
- `atlas-dashboard.html` — local run comparison dashboard.
- `social_posts.md` — X, LinkedIn and README-ready copy grounded in metrics.

## Paper replication demo

Artifact directory: `bench/results/replication_demo/`

Command:

```bash
PYTHONPATH=src:. .venv/bin/python -m atlas.cli replicate examples/replication/mini_transformer.md --observed examples/replication/mini_transformer_observed.json --out-dir bench/results/replication_demo
```

| Metric | Reported | Observed | Delta | Status |
|---|---:|---:|---:|---|
| BLEU | 28.4 | 28.1 | -0.3000 | `REPRODUCED` |
| perplexity | 4.2 | 4.25 | +0.0500 | `REPRODUCED` |

Interpretation:

- This is the new research-engine path, not just retrieval: paper text →
  extracted replication contract → experiment/dependency DAG → observed metric
  comparison → deviation analysis → follow-up hypothesis tree.
- Experiment metadata, metrics and artifacts are stored in
  `experiment_registry/experiments.sqlite`, with JSONL mirrors for GitHub
  readability.
- The demo proves the local infrastructure path is wired end to end. It does
  not prove broad real-world replication success across arbitrary papers.

Generated files:

- `replication_report.md` — human-readable replication result.
- `replication_report.json` — machine-readable contract, graph and comparisons.
- `replication_graph.mmd` — dependency graph for the replication plan.
- `replication_metrics.svg` — shareable metric visual.
- `research_project.json` — serialized central research project state.
- `research_project_report.md` — project-level report generated from state +
  registry.
- `experiment_registry/experiments.sqlite` — relational experiment/metric store.

## Stage01–04 retention snapshot

Artifact directory: `bench/results/stage1_publishable/`

Input: preserved live arXiv/S2 pool from
`bench/results/stage1_rerun/stage1_rows.json`.

| Scoring view | strict@20 | any@20 | Strict bar | Any bar |
|---|---:|---:|---|---|
| Original exact ID | 0.867 | 0.900 | FAIL | FAIL |
| Point-in-time exact ID | 0.900 | 0.933 | FAIL | FAIL |
| Point-in-time title-equivalent | 0.935 | 0.968 | FAIL | PASS |

Interpretation:

- Exact-ID scoring is still below the pre-registered strict ≥0.95@20 bar.
- Point-in-time scoring removes future records from retro-novelty evaluation.
- Title-equivalent scoring fixes provider identifier loss: the same real paper
  may arrive as an S2 hash, OpenAlex work or DOI record without an arXiv ID.
- The publishable claim is therefore narrow: any-acceptable prior-art retention
  clears the bar after chronological and title-equivalence hygiene; strict
  exact-ID linkage remains an open engineering target.

Residual exact-ID misses at N≤20 under point-in-time scoring:

- `gnn`: strict rank 53.
- `dropout`: strict rank 21.
- `instruction_tuning`: strict rank 38.

## Live no-key provider smoke

Artifact directory: `bench/results/provider_smoke/`

Queries:

- `graph neural network`
- `dropout neural networks`
- `retrieval augmented generation`

| Provider | Availability | Results | arXiv ID coverage | DOI coverage | Abstract coverage |
|---|---:|---:|---:|---:|---:|
| arXiv | 3/3 | 15 | 1.000 | 0.000 | 1.000 |
| Crossref | 3/3 | 15 | 0.000 | 1.000 | 0.267 |
| OpenAlex | 3/3 | 15 | 0.133 | 0.800 | 1.000 |

Interpretation:

- arXiv is the strongest direct arXiv-ID source.
- Crossref is a strong DOI fallback but weak on abstracts.
- OpenAlex gives broad metadata and abstracts, and reduces dependence on
  Semantic Scholar.
- This smoke benchmark proves API health and metadata shape, not retrieval
  quality across the whole benchmark set.

## Live recent-paper frontier scan

Artifact directory: `bench/results/recent_papers/`

Command:

```bash
PYTHONPATH=src:. .venv/bin/python -m atlas.cli recent "retrieval augmented generation" --days 365 --top-k 8 --per-provider 10 --out-dir bench/results/recent_papers
```

| Metric | Value |
|---|---:|
| Query | `retrieval augmented generation` |
| Window | 2025-07-04 → 2026-07-04 |
| Provider calls | 3/3 OK |
| Raw recent pool | 11 |
| Relevance-gated fresh papers returned | 2 |

This mode answers a different question from prior-art search. It is a current
frontier scan: find recent papers worth reading, keep provider receipts, and
avoid letting freshness alone dominate relevance. The query-relevance gate was
added after the first live run showed arXiv latest-sort can surface unrelated
papers that match only a loose token such as “generation.”

Generated files:

- `recent_report.json`
- `recent_report.md`
- `recent_frontier.svg`

## Live no-key workflow run

Artifact directory: `bench/results/live_workflow/`

Command:

```bash
PYTHONPATH=src:. .venv/bin/python -m atlas.cli workflow-run "retrieval augmented generation" --config configs/atlas.live_no_key.toml --data-dir bench/results/live_workflow --run-id atlas_live_no_key_deduped
```

| Metric | Value |
|---|---:|
| Workflow status | `SUCCEEDED` |
| Providers | arXiv, OpenAlex, Crossref |
| Candidates | 9 |
| Knowledge items | 9 |
| Knowledge coverage | 1.000 |

The live workflow uses the same explicit DAG as the deterministic public demo,
but with real provider responses. Candidate serialization now preserves typed
fields from slot dataclasses, so titles, sources, DOIs and arXiv IDs survive
into the knowledge graph and artifact store.

## Reproduce the public result pack

```bash
PYTHONPATH=src:. .venv/bin/python -m bench.stage1_publishable
PYTHONPATH=src:. .venv/bin/python -m bench.provider_smoke --max-results 5
PYTHONPATH=src:. .venv/bin/python -m bench.public_demo
PYTHONPATH=src:. .venv/bin/python -m atlas.cli recent "retrieval augmented generation" --days 365 --top-k 8 --per-provider 10 --out-dir bench/results/recent_papers
PYTHONPATH=src:. .venv/bin/python -m atlas.cli replicate examples/replication/mini_transformer.md --observed examples/replication/mini_transformer_observed.json --out-dir bench/results/replication_demo
```

For offline validation:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q -p no:cacheprovider
```
