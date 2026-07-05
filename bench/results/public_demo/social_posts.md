# Social copy

## X / Twitter

Built a small research-OS prototype called Atlas.

It treats literature search like an evaluated system, not a demo:
• explicit workflow DAG ran end-to-end: SUCCEEDED
• Stage01–04 any-acceptable prior-art retention@20: 0.968
• strict exact-ID retention@20: 0.935 (still below bar — identifier linkage matters)
• recent-paper frontier scan: 11 pool → 2 relevant fresh papers (2025-07-04 to 2026-07-04)
• live no-key provider smoke: 9/9 calls OK

The part I like: every claim is tied to artifacts, metrics, and a reproducible run.

## LinkedIn

I’ve been building Atlas, a claim-grounded research workflow inspired by the infrastructure habits behind serious AI systems: dataset-driven evals, explicit workflow graphs, typed component boundaries, local experiment tracking, and artifact-first reproducibility.

The latest public demo run completed with `5` retrieved candidates, `5` knowledge items, and `1.000` workflow coverage. On the preserved Stage01–04 benchmark, point-in-time title-equivalent scoring reaches `0.968` any-acceptable prior-art retention@20, while strict exact-ID linkage remains `0.935` — a useful reminder that retrieval quality and provider identifier fidelity are different problems.

I also added two live modes across arXiv, OpenAlex, and Crossref: provider health (9/9 calls OK) and a recent-paper frontier scan (11 pool → 2 relevant fresh papers (2025-07-04 to 2026-07-04)).

Next step: push the strict exact-ID path above the pre-registered 0.95 bar without hiding misses behind ambiguous metadata.

## GitHub README snippet

~~~md
### Latest reproducible demo

- Workflow: `SUCCEEDED` (`atlas_public_demo_5`)
- Candidates → knowledge items: `5` → `5`
- Knowledge coverage: `1.000`
- Stage01–04 any@20: `0.968`; strict@20: `0.935`
- Recent frontier scan: `11 pool → 2 relevant fresh papers (2025-07-04 to 2026-07-04)`
- Live provider smoke: `9/9 calls OK`

Run:

```bash
PYTHONPATH=src:. .venv/bin/python -m bench.public_demo
```
~~~
