# CLAUDE.md

This file gives future agents the project map. Treat it as operational guidance,
not marketing copy.

## What this is

Atlas is a deterministic **claim-grounded scientific evidence tracing pipeline**.
Novelty detection is one application, but the core contract is broader:

1. extract atomic proposal claims;
2. ground every extracted claim to an exact proposal `SourceSpan` with offsets;
3. retrieve candidate literature with provenance;
4. keep a high-recall candidate frontier;
5. classify evidence as entailment/contradiction through isolated reviewer calls;
6. render deterministic evidence tables with scope and stop conditions;
7. build a human-approved research tree;
8. execute pre-registered experiments through smoke, baseline, budget and write-back gates.

Atlas never claims “novel.” Its prior-art vocabulary is
`PRIOR_ART_FOUND`, `PARTIALLY_COVERED`, or
`NO_PRIOR_ART_FOUND_IN_SCOPE`. Ungrounded model-extracted claims are surfaced as
extraction/grounding rejections instead of being researched as if the proposal
actually made them.

## Commands

```bash
# Setup (Python 3.11+; prefer Homebrew Python, not Anaconda)
uv sync --extra dev

# Tests are the gate; all unit tests mock network/model judgment.
uv run pytest -q
# or, when editable install/pathing misbehaves:
PYTHONPATH=src python -m pytest -q

# Useful focused checks
uv run pytest tests/test_laws.py -q
uv run pytest tests/test_orchestrator.py tests/test_report.py tests/test_reviewer.py -q

# CLI
PYTHONPATH=src python -m atlas.cli propose ./proposal.md
PYTHONPATH=src python -m atlas.cli find "description of an idea"
PYTHONPATH=src python -m atlas.cli tree <mission-id>
PYTHONPATH=src python -m atlas.cli approve <mission-id> --branch <branch-id>
PYTHONPATH=src python -m atlas.cli register-spec experiment.json
PYTHONPATH=src python -m atlas.cli run <mission-id> --budget 40 --workspace ./experiments
PYTHONPATH=src python -m atlas.cli eval retronovelty-results.json
```

There is no linter configured. Run tests plus `python -m compileall -q src bench tests`
before syncing changes back to Desktop.

## Gotchas

- **`pythonpath = ["src"]` in `pyproject.toml` is load-bearing.** A venv built
  against the wrong Python can silently lose the editable-install path.
- **Live model calls need Ollama** by default
  (`ollama_chat/qwen2.5:7b` in `agents/llm.py`). Tests mock LiteLLM.
- **Retrieval hits arXiv + Semantic Scholar.** S2 throttles hard without
  `S2_API_KEY`. Long live sweeps must use `bench.sweep.checkpointed_sweep` and
  `CachingClient`.
- **Do not reintroduce eager heavy imports.** `proposal_reader` imports `pypdf`
  only for PDFs; `orchestrator` lazy-loads the retrieval researcher; report type
  hints must not import the NumPy-backed retrieval loop at module import time.
- **Benchmarks are evidence, not vibes.** Do not claim an improved Stage-1
  retention number until a corrected live artifact exists.

## Architecture

The system is split into a deterministic, LLM-free **kernel** (“physics”) and
replaceable **agents** (“judgment”). The orchestrator is protocol code; model
calls live behind `agents/`.

**`src/atlas/kernel/`** — invariant core:

- `objects.py`: immutable typed objects (`Mission`, `Claim`, `Verdict`,
  `Evidence`, `SourceSpan`, `Branch`, `ExperimentSpec`, `RunResult`, …).
- `store.py`: SQLite WAL object store. No update/delete API; different content
  under the same ID raises `ImmutabilityError`.
- `event_store.py`: append-only JSONL audit log.
- `state_machine.py`: event-sourced lifecycle transitions; stored object
  `.status` is the creation-time snapshot.
- `fact_store.py`: structural evidence gate. Every cited span must exist, be
  traced into the mission, and the claim must cite at least one span. Relevance
  is a reviewer verdict, not a float.
- `beliefs.py`, `memory.py`, `provenance.py`: evidence-derived belief/memory and
  provenance utilities.

**`src/atlas/claims/`** — extraction and proposal grounding:

- `extract.py`: LLM claim extraction plus deterministic token-overlap grounding
  to proposal `SourceSpan`s. Grounding returns quote and character offsets.

**`src/atlas/agents/`** — replaceable judgment:

- `llm.py`: lazy LiteLLM boundary; no direct vendor SDK imports.
- `proposer.py`: proposal decomposition.
- `researcher.py`: retrieval driver.
- `debugger.py`: code-only debugger — failing `RawRun` + source files in,
  minimal `PatchProposal` out. Structurally scoped: it may only name provided
  files, `original_snippet` must be verbatim, and it can never touch success
  criteria/specs/budgets. Proposals are advice; nothing is auto-applied.
- `reviewer.py`: decomposed verifier. First a cheap high-recall relevance
  filter keeps the candidate frontier broad; then isolated NLI calls classify
  `ENTAILS`, `CONTRADICTS`, or `NOT_ADDRESSED`. Evidence lineage is a separate
  role contract (`ORIGINAL_SOURCE`, `EXTENSION`, `IMPLEMENTATION`, `BENCHMARK`,
  `SURVEY`, `UNKNOWN`), not buried inside the stance prompt.

**`src/atlas/ingest/`** — input hygiene:

- `proposal_reader.py`: md/txt/PDF, with PDF parser imported lazily.
- `spanner.py`: offset-tracked sentence `SourceSpan`s.
- `sanitize.py` and `paper_reader.py`: untrusted content and bounded paper/PDF
  ingestion.

**`src/atlas/retrieval/`** — literature retrieval:

- `providers.py`: plugin interface/registry. New sources should implement
  `Retriever` and register; callers consume typed `Candidate`s and should not
  grow provider `if/elif` branches. `search(..., before=)` is the point-in-time
  cap; `FunctionRetriever` forwards it only to functions that declare it.
- `ladder.py`: canonical names, aliases, historical names, parent/child/adjacent
  concepts and HyDE/multipass variants.
- `ground.py`: retrieval-grounded canonicalization — the invented-name rescue.
  Relevance-filters returned titles, statistically mines candidate method names
  (colon-prefix + recurring n-grams), and injects them into the ladder even if
  the model ignores the hint. Use this over bare `build_ladder` for search.
- `search.py`: arXiv/S2/OpenAlex/Crossref clients with retry/backoff, optional
  `S2_API_KEY`/`OPENALEX_API_KEY`, and server-side date caps (`before=`) —
  without them, a query like "NeRF" returns only post-2020 follow-ups and the
  original is crowded out before client-side `date_cap` runs.
- `ids.py`: cross-provider paper identity (arXiv ↔ DOI ↔ OpenAlex ↔ S2).
  `IdentityIndex` union-finds records sharing any identifier; use its keys for
  pooling/dedup/scoring, never raw provider ids.
- `drill.py`: citation expansion and in-pool in-degree accounting.
- `snowball.py`: citation snowballing as a *standard* retrieval channel —
  expands the most proposal-similar pool members through refs+citers under
  identity keys, date-capped.
- `rank.py`: measured Stage-1 interleave ranker (kept for baseline
  comparability).
- `fuse.py`: hybrid rank fusion — RRF query consensus + SPECTER similarity +
  graph in-degree + citation count + older-first age prior, rank-normalized,
  with a floor boost for strongly graph-qualified nodes. The product path
  (`find.py`) uses this.
- `cache.py`, `find.py`, `loop.py`, `cluster.py`, `embed.py`: product search,
  cache, loop and embedding utilities.

**`src/atlas/index/`** — local semantic index: offline dense retrieval over an
arXiv metadata snapshot (`atlas index-build` / `atlas index-search`), numpy
cosine, pluggable embed backend, exposed as a `Retriever` plugin
(`LocalIndexRetriever`). This is the zero-API, CI-rerunnable channel.

**`src/atlas/tree/`** — reporting and planning:

- `report.py`: deterministic Stage-4 report. It renders proposal grounding,
  entailment/contradiction evidence tables, scope statements and rejected
  extracted claims. It only counts gate-passed spans.
- `planner.py`, `schema.py`: deterministic hypothesis tree and human approval.
- `final_report.py`: execution-result report.

**`src/atlas/execution/`** — reproducible experiment layer:

- validated specs, restricted success-criteria interpreter, smoke/baseline/full
  runner flow, Docker/Modal runner interfaces, budget ledger, write-back spans.

**`src/atlas/eval/` and `bench/`** — measurement:

- `eval/`: contamination-aware RetroNovelty scoring.
- `bench/sweep.py`: shared checkpoint/cache infrastructure for live sweeps.
- Current measured end-to-end retrieval number to beat is **18/37 = 0.486**.
- The upgraded sweep (`bench/results/stage1_upgraded/`) is reported as an honest
  before/after: base37 27/37 = 0.730 (run during a full S2 outage, −2 net vs the
  0.784 baseline), extension 12/13 = 0.923, with 6 clean rescues and 8 bounded
  `old/*` regressions. Regenerate the render with
  `python -m bench.stage1_upgraded_report`. Do **not** upgrade this into a clean
  headline win until a re-run under a healthy citation API exists.

## The 7 Laws

Executable invariants in `tests/test_laws.py`:

1. every claim needs gated evidence;
2. nothing is deleted, only superseded;
3. every object carries provenance;
4. every state transition has an event with a machine-readable reason;
5. agents are replaceable behind LiteLLM-only interfaces;
6. experience outranks opinion only at institutional memory tier;
7. predictions are pre-registered before execution.

When changing kernel behavior, run `tests/test_laws.py` first.
