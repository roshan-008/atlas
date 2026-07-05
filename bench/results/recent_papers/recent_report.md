# Recent literature report

- Query: `retrieval augmented generation`
- Window: `2025-07-05` → `2026-07-05` (365 days)
- Pool size: `60`
- Returned: `10`

## Provider receipts

| Provider | OK | Results | Error |
|---|---:|---:|---|
| arxiv | yes | 20 |  |
| openalex | yes | 20 |  |
| crossref | yes | 20 |  |

## Fresh papers

| Rank | Paper | Date | Age | Source | IDs | Score | Why surfaced |
|---:|---|---:|---:|---|---|---:|---|
| 1 | Retrieval-augmented generation for natural language processing: a survey | 2026-06-01 | 34d | openalex | doi:10.1007/s10462-026-11605-7, W4402854593 | 1.517 | 34d old, DOI, abstract, openalex |
| 2 | ReContext: Recursive Evidence Replay as LLM Harness for Long-Context Reasoning | 2026-07-02 | 3d | arxiv | arXiv:2607.02509 | 1.485 | 3d old, arXiv-linked, abstract, arxiv |
| 3 | Pool-Gated Retrieval: Beyond Retrieval-Augmented Generation Toward Accountable Evidential Admission | 2026-06-04 | 31d | crossref | doi:10.20944/preprints202606.0414.v1 | 1.485 | 31d old, DOI, abstract, crossref |
| 4 | Affordance-Compiled Intelligence: Observable-Only Cognitive Impedance Matching for No-Meta LLM-Integrated Systems | 2026-03-13 | 114d | openalex | doi:10.5281/zenodo.18717227, W3027879771 | 1.298 | 114d old, DOI, abstract, openalex |
| 5 | Adaptive Optimization for Retrieval-Augmented Generation via Diagnostic-Driven Strategy Generation | 2026-02-20 | 135d | crossref | doi:10.36227/techrxiv.177155637.75354706/v1 | 1.200 | 135d old, DOI, abstract, crossref |
| 6 | Review for "OptoChat: A large language model with retrieval augmented generation for optics" | 2026-03-09 | 118d | crossref | doi:10.1088/2515-7647/ae7491/v1/review3 | 1.167 | 118d old, DOI, crossref |
| 7 | Evaluation of Retrieval Methods in Domain-Specific Chatbots Based on Retrieval-Augmented Generation Evaluasi Metode Retrieval pada Chatbot Domain Khusus Berbasis Retrieval-Augmented Generation | 2026-01-23 | 163d | crossref | doi:10.36085/jsai.v9i1.9897 | 1.123 | 163d old, DOI, abstract, crossref |
| 8 | Retrieval-Augmented Generation for AI-Generated Content: A Survey | 2026-01-02 | 184d | openalex | doi:10.1007/s41019-025-00335-5, W7118085507 | 1.106 | 184d old, DOI, abstract, openalex |
| 9 | Comparative Performance of Retrieval Augmented Generation Tourism Chatbots | 2026-01-07 | 179d | crossref | doi:10.21070/ijins.v27i1.1836 | 1.080 | 179d old, DOI, abstract, crossref |
| 10 | Tracert-Retrieval-Augmented Generation: Boosting Multi-Hop Retrieval-Augmented Generation with Direction-Aware Graph Traversal | 2026-02-05 | 150d | crossref | doi:10.3390/engproc2025120047 | 1.079 | 150d old, DOI, crossref |

## Reproducibility

```bash
PYTHONPATH=src:. .venv/bin/python -m atlas.cli recent "retrieval augmented generation" --days 365
```
