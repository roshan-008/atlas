# Atlas

[![ci](https://github.com/roshan-008/atlas/actions/workflows/ci.yml/badge.svg)](https://github.com/roshan-008/atlas/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Architecture](https://img.shields.io/badge/Architecture-Research%20OS-purple)

> Atlas started as an attempt to automate the parts of research that I found repetitive—paper collection, experiment setup, verification, and result tracking. It explores whether the entire scientific workflow can be modeled as a deterministic execution system instead of a collection of prompt chains.

Atlas orchestrates the end-to-end scientific research lifecycle: hypothesis formulation, literature search, paper extraction, DAG planning, experiment execution, statistical verification, and artifact generation.

Rather than acting as a simple prompt chain, Atlas operates as a stateful research OS with typed workflows, local SQLite experiment tracking, automated safety gates, and deterministic evaluation benchmarks.

---

## Core System Architecture

```text
                        API / CLI / UI
                              │
                      Workflow Engine
                              │
      ┌───────────────────────┼───────────────────────┐
      ▼                       ▼                       ▼
 Retrieval Engine       Knowledge Engine       Execution Engine
      │                       │                       │
      └───────────────────────┼───────────────────────┘
                              ▼
                     Evaluation Framework
                              │
                       Artifact Store
```

- **`project.py`**: State machine tracking research state transitions (`IDEA → REVIEW → PLANNING → EXECUTION → EVALUATION → REPORT`).
- **`retrieval/`**: Multi-provider literature retrieval (arXiv, OpenAlex, Crossref) with SPECTER embedding fusion, citation snowballing, and origin paper identification.
- **`replication/`**: Automated paper target extraction, contract building, reported-vs-observed metric comparison, and deviation analysis.
- **`experiments/`**: Dependency DAG planner, task family classification (Quantization, VAE, Sequence/Transformers, RL/World Models, Graph), ablation planning, and SQLite metric recording.
- **`execution/`**: Local SubprocessRunner & Docker/Modal interfaces with multi-tier execution gates (`smoke → full`) and budget enforcement.
- **`agents/`**: Modular LiteLLM boundary wrapping local LLM backends (e.g. Ollama `qwen2.5:7b`) with fallback paths for offline execution.

---

## Quick Start

Requires Python 3.11+.

```bash
# Install dependencies
uv sync --extra dev

# Run full offline test suite
uv run pytest -q

# Start the interactive Atlas Research Console (web UI + API service)
cd web && npm run dev
```

The web console opens at `http://localhost:5174` (Vite UI) backed by the Node/Express service on `http://localhost:5178`.

---

## Command Line Interface

```bash
# Search literature for prior art and render provenance graph
atlas find "VQ-VAE for CelebA image generation"

# Discover recent literature within a published window
atlas recent "retrieval augmented generation" --days 365

# Replicate a research paper contract
atlas replicate examples/replication/mini_transformer.md \
    --observed examples/replication/mini_transformer_observed.json \
    --out-dir bench/results/replication_demo

# Run full autonomous research workflow
atlas workflow-run "graph neural network retrieval" --config configs/atlas.offline.toml
```

---

## Benchmarks & Evaluation

| Benchmark Suite | Result | System Capability |
|---|---:|---|
| Deterministic Missions (5,000 runs) | 1.000 accuracy | State machine & kernel gate reliability at scale |
| Prior-Art Retrieval (Title-Equiv @20) | 0.968 recall | Multi-provider retrieval + SPECTER fusion |
| Claim Extraction & Grounding | 0.944 recall | Span-grounded proposal parsing |
| Live Multi-Provider API Sweep | 9/9 calls OK | Fallback stack across arXiv, OpenAlex, and Crossref |
| Automated Experiment Gates | `smoke → full` | Local process isolation, safety scan, and budget cap |

---

## Repository Structure

```text
atlas/
├── README.md
├── pyproject.toml
├── src/
│   └── atlas/
│       ├── agents/          # LLM boundaries & prompt modules
│       ├── claims/          # Grounded claim extraction
│       ├── core/            # Registry, artifacts, & contracts
│       ├── eval/            # Evaluation harnesses & RetroNovelty benchmarks
│       ├── execution/       # Subprocess runner, smoke gate, & budget ledger
│       ├── experiments/     # DAG planner, ablations, & SQLite registry
│       ├── ingest/          # Document & paper parsing
│       ├── kernel/          # State machines, memory, & event store
│       ├── replication/     # Paper extraction, schema, & comparisons
│       ├── retrieval/       # arXiv/OpenAlex/Crossref sweeps & rank fusion
│       ├── tree/            # Research tree planning & reports
│       └── workflow/        # LangGraph-style workflow engine
├── bench/                   # Benchmark suites & evaluation scripts
├── configs/                 # Runtime configurations
├── docs/                    # Architecture, laws, threat model, & results
├── examples/                # Example papers & replication manifests
├── tests/                   # Offline test suites
└── web/                     # React/TypeScript console & Express service
```

---

## License

MIT License.
