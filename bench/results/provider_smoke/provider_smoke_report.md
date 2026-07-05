# Live provider smoke benchmark

This smoke benchmark exercises Atlas's no-key scholarly metadata stack on
real provider responses. It is intentionally small: its purpose is API
health, identifier coverage and reproducibility, not a claim of retrieval
quality.

## Provider summary

| Provider | Availability | Mean latency | Results | arXiv ID coverage | DOI coverage | Abstract coverage |
|---|---:|---:|---:|---:|---:|---:|
| arxiv | 3/3 | 202.1 ms | 15 | 1.000 | 0.000 | 1.000 |
| crossref | 3/3 | 2392.7 ms | 15 | 0.000 | 1.000 | 0.267 |
| openalex | 3/3 | 1815.2 ms | 15 | 0.133 | 0.800 | 1.000 |

## Per-query detail

| Query | Provider | OK | Latency | Results | Top title | Error |
|---|---|---:|---:|---:|---|---|
| graph neural network | arxiv | yes | 409.1 ms | 5 | A Tutorial about Random Neural Networks in Supervised Learning |  |
| graph neural network | openalex | yes | 2572.3 ms | 5 | The Graph Neural Network Model |  |
| graph neural network | crossref | yes | 3196.4 ms | 5 | NuGraph2: A Graph Neural Network for Neutrino Event Reconstruction |  |
| dropout neural networks | arxiv | yes | 147.9 ms | 5 | Towards Dropout Training for Convolutional Neural Networks |  |
| dropout neural networks | openalex | yes | 1080.7 ms | 5 | Dropout: a simple way to prevent neural networks from overfitting |  |
| dropout neural networks | crossref | yes | 1832.7 ms | 5 | Biased Dropout and Crossmap Dropout: Learning towards effective Dropout regularization in convolutional neural network |  |
| retrieval augmented generation | arxiv | yes | 49.4 ms | 5 | AR-RAG: Autoregressive Retrieval Augmentation for Image Generation |  |
| retrieval augmented generation | openalex | yes | 1792.5 ms | 5 | Retrieval-Augmented Generation for Large Language Models: A Survey |  |
| retrieval augmented generation | crossref | yes | 2148.9 ms | 5 | Efficient Information Retrieval and Response Generation with Retrieval-Augmented Generation (RAG) |  |

## Reproducibility

```bash
PYTHONPATH=src:. .venv/bin/python -m bench.provider_smoke --max-results 5
```
