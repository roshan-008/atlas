# Stage 01–04 publishable benchmark snapshot

Input artifact: `bench/results/stage1_rerun/stage1_rows.json` (preserved live arXiv/S2 retrieval pool).

## Headline

| Metric | Strict target present | strict@20 | any@20 | strict bar | any bar |
|---|---:|---:|---:|---|---|
| original_exact_id | 30/37 | 0.867 | 0.900 | FAIL | FAIL |
| point_in_time_exact_id | 30/37 | 0.900 | 0.933 | FAIL | FAIL |
| point_in_time_title_equiv | 31/37 | 0.935 | 0.968 | FAIL | PASS |

## 2x2 cell breakdown (point-in-time, title-equivalent)

The core analytical claim: retrieval failure concentrates by era x
name-derivability, not uniformly.

| Cell | n | has strict target | strict@20 | any@20 | pool misses |
|---|---:|---:|---:|---:|---|
| old/coined | 9 | 8 | 1.000 | 1.000 | `nerf` |
| old/derivable | 10 | 10 | 0.900 | 0.900 | none |
| recent/coined | 8 | 6 | 1.000 | 1.000 | `ssm_mamba`, `constitutional_ai` |
| recent/derivable | 10 | 7 | 0.857 | 1.000 | `self_consistency`, `sliding_window_attention`, `mixture_of_depths` |

## Interpretation

- Exact-id retention measures identifier linkage, not just literature recall.
- Point-in-time scoring removes future arXiv records from retro-novelty evaluation.
- Title-equivalent scoring counts the same real paper when provider metadata lacks arXiv externalIds.

## Residual exact-id misses at N≤20 under point-in-time scoring

- `gnn` (old/derivable): strict rank 53
- `dropout` (old/coined): strict rank 21
- `instruction_tuning` (recent/derivable): strict rank 38

## Reproducibility

```bash
PYTHONPATH=src:. .venv/bin/python -m bench.stage1_publishable
```
