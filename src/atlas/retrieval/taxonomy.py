"""A small, bundled concept taxonomy (§4.1 grounding).

The Stage-2 decomposition benchmark showed the 7B does not *rank* concepts wrong —
it *invents* terminology it cannot recall ("Input-Dependent Linear Recurrent Layer"
instead of "Mamba"/"state space model"). Two things need a fixed vocabulary of real
method names to exist:

  1. **Grounding** — snap a generated term to a known canonical name when it is a near
     variant, so the ladder *maps* instead of *invents* (it cannot rescue a fully
     hallucinated name — that is what retrieval-feedback multi-pass is for — but it
     removes the easy misses).
  2. **False-Canonicalization scoring** — distinguish a *related real concept* (in the
     taxonomy, wrong target) from an *invented* one (in no taxonomy), which are very
     different failure modes for a research assistant.

This is a v0 SEED, deliberately small and hand-curated. It is meant to be replaced by
a real external taxonomy (PapersWithCode methods / CSO / arXiv category concepts); the
public surface (`is_known`, `ground`, `nearest`) is what callers depend on, not the list.
"""

from __future__ import annotations

import re

# Canonical method / concept names across the areas the benchmark touches, plus
# enough neighbours that a *real but wrong* term (e.g. "contrastive learning" for a
# CLIP proposal) is recognized as KNOWN rather than mislabelled as invented.
_TAXONOMY: tuple[str, ...] = (
    # sparsity / conditional compute
    "mixture of experts", "sparsely-gated mixture of experts", "switch transformer",
    "conditional computation", "expert routing", "top-k routing", "sparse attention",
    # retrieval-augmented
    "retrieval-augmented generation", "retrieval-augmented language model",
    "dense passage retrieval", "open-domain question answering", "in-context learning",
    "knowledge-grounded generation",
    # diffusion / generative
    "denoising diffusion probabilistic model", "diffusion model", "score-based generative model",
    "diffusion policy", "flow matching", "stochastic interpolants",
    "variational autoencoder", "generative adversarial network", "normalizing flow",
    # sequence models
    "state space model", "structured state space", "selective state space", "mamba",
    "linear attention", "recurrent neural network", "long short-term memory",
    "transformer", "attention mechanism", "linear recurrent unit",
    # normalization
    "batch normalization", "layer normalization", "root mean square normalization",
    # decoding / inference efficiency
    "speculative decoding", "speculative sampling", "assisted generation",
    "beam search", "nucleus sampling", "key-value cache",
    # multimodal / representation
    "contrastive language-image pretraining", "contrastive learning",
    "self-supervised learning", "masked autoencoder", "vision transformer",
    "zero-shot classification", "image-text retrieval", "mutual information maximization",
    # alignment / preference
    "direct preference optimization", "reinforcement learning from human feedback",
    "proximal policy optimization", "reward modeling", "preference optimization",
    "constitutional ai", "supervised fine-tuning",
    # efficient adaptation
    "low-rank adaptation", "parameter-efficient fine-tuning", "adapter tuning",
    "prefix tuning", "prompt tuning", "quantization", "knowledge distillation",
    # graph / other
    "graph neural network", "graph convolutional network", "message passing",
    "contrastive predictive coding", "curriculum learning", "meta-learning",
    "federated learning",
    # reasoning / prompting
    "chain-of-thought", "step-by-step reasoning", "scratchpad",
    # 3d / vision synthesis
    "neural radiance field", "novel view synthesis", "volumetric rendering",
    "implicit neural representation",
)

_TOKEN = re.compile(r"[a-z0-9]+")


def _norm(s: str) -> str:
    return " ".join(_TOKEN.findall(s.lower()))


_NORMALIZED: dict[str, str] = {_norm(t): t for t in _TAXONOMY}
_TOKENSETS: dict[str, frozenset[str]] = {
    canon: frozenset(_norm(canon).split()) for canon in _TAXONOMY
}

# Short acronyms that must match as whole tokens, mapped to their canonical name.
_ACRONYMS: dict[str, str] = {
    "moe": "mixture of experts",
    "rag": "retrieval-augmented generation",
    "ssm": "state space model",
    "dpo": "direct preference optimization",
    "rlhf": "reinforcement learning from human feedback",
    "lora": "low-rank adaptation",
    "peft": "parameter-efficient fine-tuning",
    "clip": "contrastive language-image pretraining",
    "vae": "variational autoencoder",
    "gan": "generative adversarial network",
    "vit": "vision transformer",
    "gnn": "graph neural network",
    "gcn": "graph convolutional network",
    "ppo": "proximal policy optimization",
    "cot": "chain-of-thought",
    "nerf": "neural radiance field",
}


def nearest(term: str, *, min_overlap: float = 0.6) -> str | None:
    """Closest canonical taxonomy entry for `term`, or None if nothing is close.

    Exact (normalized) match and acronyms first; otherwise Jaccard token overlap
    above `min_overlap`. Conservative on purpose — grounding must not *invent* a
    match, only recover near-variants of real names."""
    n = _norm(term)
    if not n:
        return None
    if n in _NORMALIZED:
        return _NORMALIZED[n]
    if n in _ACRONYMS:
        return _ACRONYMS[n]
    toks = frozenset(n.split())
    if not toks:
        return None
    best: tuple[float, str] | None = None
    for canon, canon_toks in _TOKENSETS.items():
        inter = len(toks & canon_toks)
        if not inter:
            continue
        jac = inter / len(toks | canon_toks)
        if best is None or jac > best[0]:
            best = (jac, canon)
    if best is not None and best[0] >= min_overlap:
        return best[1]
    return None


def is_known(term: str) -> bool:
    """True if `term` denotes a real, recognized concept (exact, acronym, or a close
    variant). Used to tell an *invented* term apart from a *related real* one."""
    return nearest(term) is not None


def ground(terms: list[str]) -> list[str]:
    """Map each term onto its canonical taxonomy name where a close one exists, else
    keep it as-is; de-duplicate preserving order. This is the grounding step: the
    ladder's private wording is snapped onto accepted names before it becomes a query."""
    out: list[str] = []
    for t in terms:
        grounded = nearest(t) or t.strip()
        if grounded and grounded not in out:
            out.append(grounded)
    return out
