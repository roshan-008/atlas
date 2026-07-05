#!/usr/bin/env python3
"""Map a research statement to a concrete experiment *family*.

The console must not run the same experiment (and draw the same plan) for every
idea. This module classifies a statement into one of a small set of families,
each of which has (a) a distinct plan shape in the execution graph and (b) a
genuinely different real computation behind its branches in
``branch_experiment.py``. Both ``find_runner`` (which draws the plan) and
``execute_runner`` (which runs it) import from here so the two never drift.

Classification is deterministic keyword matching — no model call. The order of
the rules matters: more specific families are checked first (e.g. "VQ-VAE" is
quantization, not generative, even though it contains "VAE").
"""
from __future__ import annotations

import re

# (family_key, [keywords]) — first family with a hit wins.
RULES: list[tuple[str, list[str]]] = [
    ("quantization", ["vq-vae", "vqvae", "vq vae", " vq", "codebook", "quantiz",
                      "discrete latent", "discrete code", "tokeniz", "residual vector"]),
    ("rl", ["reinforcement learning", "reinforcement-learning", " rl ", "dreamer",
            "world model", "world-model", "model-based rl", " ppo", " dqn", " a3c",
            " sac", "actor-critic", "actor critic", " ddpg", "policy gradient",
            "q-learning", "reward", "gym", "mujoco", "atari", "imagination",
            "model predictive", "latent imagination", "dream to control"]),
    ("graph", ["graph neural", "gnn", "message passing", "node classif",
               "link predict", "spectral cluster", "stochastic block", "graph ",
               " graph", "networkx", "adjacency"]),
    ("sequence", ["transformer", "attention", "language model", " llm", "n-gram",
                  "ngram", "next token", "next-token", "autoregress", "sequence model",
                  "machine translation", " nlp"]),
    ("generative", ["diffusion", " gan", "generative adversarial", " vae",
                    "autoencoder", "auto-encoder", "generative", "density estimation",
                    "image synthesis", "sampling", "normalizing flow"]),
    ("representation", ["contrastive", "embedding", "retrieval", "representation learn",
                        "self-supervis", "self supervis", "metric learning", "siamese",
                        " clip", "nearest neighbor", "nearest-neighbour"]),
    ("classification", ["classif", "recogni", "supervised", "detection", "segmentation",
                        "labelling", "labeling", "predict the class"]),
    ("optimization", ["optimiz", "convergence", "gradient descent", " sgd", " adam",
                      "momentum", "training dynamics", "loss landscape", "second-order"]),
]

DEFAULT_FAMILY = "generative"


def classify(idea: str) -> str:
    """Return the family key for a research statement."""
    text = f" {idea.lower()} "
    for family, keys in RULES:
        for k in keys:
            if k in text:
                return family
    return DEFAULT_FAMILY


# Per-family metadata. `prep` is an optional extra node inserted between the data
# stage and training — it changes the *shape* of the graph, not just its labels,
# so different families produce visibly different DAGs. `branches` are the three
# decision points (their names must contain "ablat"/"scal"/"robust" so the runner
# can resolve the variant). `size_label`/`score_name` label the scaling series.
FAMILY_META: dict[str, dict] = {
    "quantization": {
        "label": "Vector quantization / discrete codes",
        "prep": None,
        "implement": "implement the quantizer — codebook + straight-through estimator — with pinned seeds",
        "train": "learn the codebook by Lloyd iteration and measure reconstruction",
        "score_name": "reconstruction score",
        "size_label": "codebook size K",
        "branches": [
            ("abl", "Codebook ablation", "remove k-means++ init and dead-code revival, re-measure reconstruction", "the two components contribute beyond 0.05"),
            ("scale", "Codebook-size scaling", "sweep codebook size K and trace the capacity curve", "reconstruction rises with K"),
            ("robust", "Seed robustness", "sweep 8 seeds and report mean and spread", "std across seeds < 0.05"),
        ],
    },
    "classification": {
        "label": "Supervised classification",
        "prep": ("features", "Feature pipeline", "standardize features and fix the label space", ["features"]),
        "implement": "implement the classifier head (logistic regression) with pinned seeds",
        "train": "fit the classifier and measure held-out accuracy",
        "score_name": "test accuracy",
        "size_label": "training examples",
        "branches": [
            ("abl", "Standardization ablation", "drop feature standardization and re-measure accuracy", "standardization contributes beyond 0.05"),
            ("scale", "Training-set-size scaling", "sweep training-set size and trace the learning curve", "accuracy rises with data"),
            ("robust", "Seed robustness", "sweep 8 seeds and report mean and spread", "std across seeds < 0.05"),
        ],
    },
    "representation": {
        "label": "Representation / retrieval learning",
        "prep": ("encode", "Build embeddings", "encode items into the representation space", ["embeddings"]),
        "implement": "implement the encoder and the similarity metric",
        "train": "index the embeddings and measure nearest-neighbour retrieval precision",
        "score_name": "precision@5",
        "size_label": "embedding dim",
        "branches": [
            ("abl", "Normalization ablation", "remove centering + L2 normalization and re-measure precision", "normalization contributes beyond 0.05"),
            ("scale", "Embedding-dimension scaling", "sweep embedding dimension and trace precision", "precision rises with dimension"),
            ("robust", "Seed robustness", "sweep 8 seeds and report mean and spread", "std across seeds < 0.05"),
        ],
    },
    "generative": {
        "label": "Generative / density modeling",
        "prep": ("manifold", "Estimate manifold", "fit the latent basis of the data manifold", ["basis"]),
        "implement": "implement the encoder/decoder (low-rank autoencoder core) with pinned seeds",
        "train": "reconstruct held-out data and measure fidelity",
        "score_name": "reconstruction fidelity",
        "size_label": "latent dim",
        "branches": [
            ("abl", "Centering ablation", "drop mean-centering and re-measure reconstruction fidelity", "centering contributes beyond 0.05"),
            ("scale", "Latent-dimension scaling", "sweep latent dimension and trace fidelity", "fidelity rises with latent dim"),
            ("robust", "Seed robustness", "sweep 8 seeds and report mean and spread", "std across seeds < 0.05"),
        ],
    },
    "optimization": {
        "label": "Optimization / training dynamics",
        "prep": None,
        "implement": "implement the optimizer (momentum gradient descent) on the objective",
        "train": "run the optimizer and measure the optimality gap",
        "score_name": "1/(1+gap)",
        "size_label": "iterations",
        "branches": [
            ("abl", "Momentum ablation", "turn momentum off and re-measure the optimality gap", "momentum contributes beyond 0.05"),
            ("scale", "Iteration-budget scaling", "sweep the iteration budget and trace convergence", "the gap shrinks with iterations"),
            ("robust", "Seed robustness", "sweep 8 seeds and report mean and spread", "std across seeds < 0.05"),
        ],
    },
    "sequence": {
        "label": "Sequence / language modeling",
        "prep": ("vocab", "Vocabulary & source", "fix the vocabulary and the token source", ["vocab"]),
        "implement": "implement the n-gram predictor with add-α smoothing",
        "train": "estimate transitions and measure next-token accuracy",
        "score_name": "next-token accuracy",
        "size_label": "training tokens",
        "branches": [
            ("abl", "Smoothing ablation", "remove add-α smoothing and re-measure next-token accuracy", "smoothing contributes beyond 0.05"),
            ("scale", "Corpus-size scaling", "sweep corpus size and trace accuracy", "accuracy rises with corpus size"),
            ("robust", "Seed robustness", "sweep 8 seeds and report mean and spread", "std across seeds < 0.05"),
        ],
    },
    "graph": {
        "label": "Graph / network learning",
        "prep": ("build_graph", "Construct graph", "build the graph and seed a few labels", ["graph"]),
        "implement": "implement label propagation over the graph",
        "train": "propagate labels and measure node-classification accuracy",
        "score_name": "node accuracy",
        "size_label": "nodes",
        "branches": [
            ("abl", "Structure ablation", "ignore the edges (predict without the graph) and re-measure accuracy", "graph structure contributes beyond 0.05"),
            ("scale", "Graph-size scaling", "grow the graph and trace accuracy", "accuracy rises with graph size"),
            ("robust", "Seed robustness", "sweep 8 seeds and report mean and spread", "std across seeds < 0.05"),
        ],
    },
    "rl": {
        "label": "Reinforcement learning / world models",
        "prep": ("env", "Build environment", "construct the simulated environment and reward signal", ["env", "reward"]),
        "implement": "implement the agent (policy + optional world model) with pinned seeds",
        "train": "train the agent and measure cumulative reward",
        "score_name": "episode return",
        "size_label": "training steps",
        "branches": [
            ("abl", "Component ablation", "remove the world model / key component and re-measure return", "the component contributes beyond 0.05"),
            ("scale", "Training-step scaling", "sweep training steps and trace the learning curve", "return rises with training steps"),
            ("robust", "Seed robustness", "sweep 8 seeds and report mean and spread", "std across seeds < 0.05"),
        ],
    },
}


def meta(family: str) -> dict:
    return FAMILY_META.get(family, FAMILY_META[DEFAULT_FAMILY])
