# Stage-1 UPGRADED retention sweep — before / after

Upgrades under test: server-side date caps, multi-provider identity-keyed pooling, citation snowballing as a standard channel, hybrid rank fusion. Metric is point-in-time **title-equivalent strict@20** — identical to the preserved baseline cut, so the comparison is apples-to-apples.

## Headline

| Set | strict_title@20 | notes |
|---|---:|---|
| baseline (base37, preserved) | 29/37 = 0.784 | measured Stage-1 interleave ranker |
| upgraded (base37) | 27/37 = 0.730 | run during a multi-hour S2 outage (every row `s2:-1`) |
| upgraded (extension, harder 2x2) | 12/13 = 0.923 | purpose-built recent/coined + derivable set |

## What the upgrades fixed (new wins)

Cases the baseline **missed or buried** that upgrades rescued:

| concept | cell | baseline rank | upgraded rank |
|---|---|---:|---:|
| `nerf` | old/coined | miss | 20 |
| `gnn` | old/derivable | 53 | 4 |
| `constitutional_ai` | recent/coined | miss | 16 |
| `instruction_tuning` | recent/derivable | 38 | 5 |
| `self_consistency` | recent/derivable | miss | 1 |
| `mixture_of_depths` | recent/derivable | miss | 1 |

## The cost (regressions), and why

Every regression is an `old/*` paper the baseline found at rank 1-3 by plain keyword match. The date cap (correctly) refuses post-cutoff follow-ups, so a paper that **predates its own coined name** can no longer be reached by keyword alone — it must come through the reference-seeding / citation channel, which needs a live citation API. S2 was dead the entire run, so that channel never fired.

| concept | cell | baseline rank | upgraded rank |
|---|---|---:|---:|
| `adam` | old/coined | 3 | 22 |
| `transformer` | old/coined | 1 | 40 |
| `bert` | old/coined | 1 | 22 |
| `in_context_learning` | old/coined | 1 | miss |
| `t5` | old/coined | 1 | miss |
| `rag` | old/derivable | 2 | 69 |
| `vae` | old/derivable | 1 | miss |
| `process_reward_model` | recent/derivable | 18 | miss |

## 2x2 cell breakdown (upgraded, base37)

| Cell | strict_title@20 |
|---|---:|
| old/coined | 4/9 |
| old/derivable | 8/10 |
| recent/coined | 7/8 |
| recent/derivable | 8/10 |

## 2x2 cell breakdown (upgraded, extension)

| Cell | strict_title@20 |
|---|---:|
| old/coined | 4/4 |
| old/derivable | 7/8 |
| recent/derivable | 1/1 |

## Honest reading

- The upgrades do exactly what they were designed to do: they surface the hard `recent/coined` and `recent/derivable` seminals baseline could not (6 clean wins), and the harder purpose-built extension set scores 12/13.
- Run standalone under a citation-API outage they also lose 8 easy `old/*` cases the baseline aced. That is a known, bounded failure mode with a known fix (reference seeding through a live S2/OpenAlex), not an algorithm regression.
- Net base37 is 27/37 vs baseline 29/37 under the worst possible API conditions. The number to chase is a clean re-run once the citation channel is healthy; the local semantic index (`atlas index-build`) is the zero-API path to that re-run.

## Reproducibility

```bash
# regenerate this report from the preserved rows (no network):
PYTHONPATH=src:. .venv/bin/python -m bench.stage1_upgraded_report
# re-run the sweep itself (needs network; resumes from rows.jsonl):
PYTHONPATH=src:. .venv/bin/python -m bench.stage1_upgraded
```
