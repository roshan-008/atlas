# Recent literature report

- Query: `retrieval augmented generation`
- Window: `2025-07-04` → `2026-07-04` (365 days)
- Pool size: `11`
- Returned: `2`

## Provider receipts

| Provider | OK | Results | Error |
|---|---:|---:|---|
| arxiv | yes | 10 |  |
| openalex | yes | 10 |  |
| crossref | yes | 10 |  |

## Fresh papers

| Rank | Paper | Date | Age | Source | IDs | Score | Why surfaced |
|---:|---|---:|---:|---|---|---:|---|
| 1 | ReContext: Recursive Evidence Replay as LLM Harness for Long-Context Reasoning | 2026-07-02 | 2d | arxiv | arXiv:2607.02509 | 1.488 | 2d old, arXiv-linked, abstract, arxiv |
| 2 | On Faithful Citations in Retrieval Augmented Generation | 2026-01-15 | 170d | crossref | doi:10.14711/thesis-hdl167778 | 1.024 | 170d old, DOI, crossref |

## Reproducibility

```bash
PYTHONPATH=src:. .venv/bin/python -m atlas.cli recent "retrieval augmented generation" --days 365
```
