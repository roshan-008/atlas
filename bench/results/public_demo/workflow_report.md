# Atlas public demo result pack

Atlas is a typed, observable research workflow for claim-grounded prior-art
search and experiment execution. This result pack runs the implemented
workflow engine end-to-end with a deterministic retriever and links it to
the latest live-provider and Stage01–04 benchmark artifacts.

## End-to-end workflow run

- Run ID: `atlas_public_demo_5`
- Status: `SUCCEEDED`
- Query: `retrieval augmented generation for scientific literature review`
- Candidates retrieved: `5`
- Knowledge items built: `5`
- Knowledge coverage: `1.000`
- Evaluation bars passed: `True`

## Workflow node trace

| Node | Status | Attempts | Outputs |
|---|---:|---:|---|
| intake | SUCCEEDED | 1 | normalized_query |
| retrieval | SUCCEEDED | 1 | candidates, retrieval_receipts |
| knowledge | SUCCEEDED | 1 | knowledge_graph, knowledge_items |
| execution | SUCCEEDED | 1 | execution_results |
| evaluation | SUCCEEDED | 1 | passed_bars, scores |
| artifact_publish | SUCCEEDED | 1 | final_artifact_id |

## Benchmark headlines

| Artifact | Result | Interpretation |
|---|---:|---|
| Stage01–04 point-in-time title-equivalent any@20 | 0.968 | PASS against the 0.95 prior-art retention bar |
| Stage01–04 point-in-time title-equivalent strict@20 | 0.935 | FAIL for exact strict-target linkage |
| Live no-key provider calls | 9/9 calls OK | arXiv + OpenAlex + Crossref fallback stack is healthy for the smoke set |
| Recent-paper frontier scan | 11 pool → 2 relevant fresh papers (2025-07-04 to 2026-07-04) | current-awareness mode with relevance gating, not a novelty verdict |

## Generated artifacts

- `final_state.json` → `sha256:bab79f73d2931c24069b98a9ed39ebb534da67a8fb24857c7dc3bead7dc1c94f`
- `workflow_run.json` → `sha256:9a43ec2da4403fca0aadfe34b6672f4dfc304a6e2804fcbd186fbd9b1f67997a`
- `workflow_events.json` → `sha256:5b84fb44e39854d4623b0e84ca2a4223d3d9227776a5b6f4ddafee0c082d21ce`

## Local result files

- `workflow_summary.json`
- `workflow_status.svg`
- `workflow_graph.mmd`
- `atlas-dashboard.html`
- `social_posts.md`

## Reproduce

```bash
PYTHONPATH=src:. .venv/bin/python -m bench.stage1_publishable
PYTHONPATH=src:. .venv/bin/python -m bench.provider_smoke --max-results 5
PYTHONPATH=src:. .venv/bin/python -m atlas.cli recent "retrieval augmented generation" --days 365 --top-k 8 --per-provider 10 --out-dir bench/results/recent_papers
PYTHONPATH=src:. .venv/bin/python -m bench.public_demo
```
