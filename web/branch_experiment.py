#!/usr/bin/env python3
"""One real experiment per task family — a genuinely different computation each.

The console classifies a research statement into a family (see task_family.py)
and runs the matching computation here through Atlas's real smoke -> full engine.
Every family exposes a single `score(seed, steps, cap, ablate) -> float` in (0,1]
(higher is better), plus a default capacity and a scaling sweep. The three
branches are real manipulations of that computation:

  ablation    toggle a real component off (ablate=True) and report the drop
  scaling     sweep the capacity knob `cap` and trace the curve
  robustness  fix the method, sweep 8 seeds, report mean and spread
  main        the method at its default capacity

This file is self-contained (stdlib + numpy only): the runner executes it with a
minimal environment, so it cannot import the rest of the repo. It is invoked as
`python branch_experiment.py <variant> <family>` and writes JSONL metrics to
ATLAS_METRICS_PATH, which Atlas reads back and checks against the criterion.
"""
import json
import os
import sys

import numpy as np


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------- quantization
def vq_score(seed: int, steps: int, cap: int, ablate: bool) -> float:
    """VQ-VAE quantizer core: a codebook learned by Lloyd iteration."""
    rng = _rng(seed)
    K = int(cap)
    centers = rng.normal(size=(8, 16)) * 4.0
    assign = rng.integers(0, 8, size=512)
    data = centers[assign] + rng.normal(size=(512, 16)) * 0.3
    kpp = revive = not ablate  # ablation removes k-means++ init and dead-code revival
    if kpp:
        cb = data[rng.integers(0, len(data), size=1)].copy()
        while len(cb) < K:
            d = ((data[:, None, :] - cb[None, :, :]) ** 2).sum(-1).min(1)
            cb = np.vstack([cb, data[rng.choice(len(data), p=d / d.sum())]])
    else:
        cb = rng.normal(size=(K, 16))
    for _ in range(max(steps, 1)):
        idx = ((data[:, None, :] - cb[None, :, :]) ** 2).sum(-1).argmin(1)
        for k in range(K):
            pts = data[idx == k]
            if len(pts):
                cb[k] = pts.mean(0)
            elif revive:
                cb[k] = data[rng.integers(0, len(data))]
    idx = ((data[:, None, :] - cb[None, :, :]) ** 2).sum(-1).argmin(1)
    return 1.0 / (1.0 + float(((data - cb[idx]) ** 2).mean()))


# -------------------------------------------------------------- classification
def clf_score(seed: int, steps: int, cap: int, ablate: bool) -> float:
    """Logistic regression on anisotropic Gaussian classes; ablation drops
    feature standardization so the raw scale spread hurts gradient descent."""
    rng = _rng(seed)
    n, d = int(cap), 12
    scale = np.geomspace(0.5, 40.0, d)
    w_true = rng.normal(size=d)

    def sample(m):
        X = rng.normal(size=(m, d)) * scale
        y = ((X / scale) @ w_true + rng.normal(size=m) * 0.5 > 0).astype(float)
        return X, y

    Xtr, ytr = sample(n)
    Xte, yte = sample(400)
    if not ablate:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    w, b, lr = np.zeros(d), 0.0, 0.1
    for _ in range(max(steps, 1)):
        g = 1 / (1 + np.exp(-(Xtr @ w + b))) - ytr
        w -= lr * (Xtr.T @ g / n + 1e-3 * w)
        b -= lr * g.mean()
    return float(((Xte @ w + b > 0).astype(float) == yte).mean())


# -------------------------------------------------------------- representation
def repr_score(seed: int, steps: int, cap: int, ablate: bool) -> float:
    """kNN retrieval precision on clustered embeddings; ablation removes
    centering + L2 normalization so an anisotropic corruption dominates."""
    rng = _rng(seed)
    d, C, per = int(cap), 8, 24
    protos = rng.normal(size=(C, d))
    labels = np.repeat(np.arange(C), per)
    emb = (protos[labels] + rng.normal(size=(C * per, d)) * 0.9) * np.geomspace(0.3, 3.0, d)
    if not ablate:
        emb = emb - emb.mean(0)
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -1e9)
    nn = np.argsort(-sim, axis=1)[:, :5]
    return float((labels[nn] == labels[:, None]).mean())


# ----------------------------------------------------------------- generative
def gen_score(seed: int, steps: int, cap: int, ablate: bool) -> float:
    """Low-rank (PCA) autoencoder reconstruction; ablation drops mean-centering
    so an entire component is wasted representing the offset."""
    rng = _rng(seed)
    D, r0, r = 24, 6, int(cap)
    basis = rng.normal(size=(r0, D))
    data = rng.normal(size=(400, r0)) @ basis + rng.normal(size=(400, D)) * 0.2
    mu = np.zeros(D) if ablate else data.mean(0)
    Xc = data - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Vr = Vt[:r]
    recon = (Xc @ Vr.T) @ Vr + mu
    return 1.0 / (1.0 + float(((data - recon) ** 2).mean()))


# ---------------------------------------------------------------- optimization
def opt_score(seed: int, steps: int, cap: int, ablate: bool) -> float:
    """Gradient descent with momentum on an ill-conditioned convex quadratic;
    ablation turns momentum off so convergence stalls. `cap` is the iteration
    budget, so the scaling sweep traces a real convergence curve."""
    rng = _rng(seed)
    d = 20
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    eig = np.geomspace(1.0, 100.0, d)
    A = (Q * eig) @ Q.T
    b = rng.normal(size=d)
    xstar = np.linalg.solve(A, b)
    fstar = 0.5 * xstar @ A @ xstar - b @ xstar
    x, v = np.zeros(d), np.zeros(d)
    lr, beta = 1.0 / eig.max(), (0.0 if ablate else 0.9)
    for _ in range(max(int(cap), 1)):
        v = beta * v + (A @ x - b)
        x = x - lr * v
    gap = float((0.5 * x @ A @ x - b @ x) - fstar)
    return 1.0 / (1.0 + max(gap, 0.0))


# ------------------------------------------------------------------- sequence
def seq_score(seed: int, steps: int, cap: int, ablate: bool) -> float:
    """Bigram next-token prediction on a synthetic Markov source; ablation
    removes add-α smoothing so unseen contexts collapse. `cap` = corpus size."""
    rng = _rng(seed)
    V = 20
    T = rng.random((V, V)) ** 3
    T /= T.sum(1, keepdims=True)

    def gen(m):
        s = np.empty(m, dtype=int)
        s[0] = rng.integers(V)
        for i in range(1, m):
            s[i] = rng.choice(V, p=T[s[i - 1]])
        return s

    train, test = gen(int(cap)), gen(300)
    counts = np.zeros((V, V))
    np.add.at(counts, (train[:-1], train[1:]), 1.0)
    P = counts + (0.0 if ablate else 1.0)
    rs = P.sum(1, keepdims=True)
    rs[rs == 0] = 1
    P = P / rs
    return float((P[test[:-1]].argmax(1) == test[1:]).mean())


# ---------------------------------------------------------------------- graph
def graph_score(seed: int, steps: int, cap: int, ablate: bool) -> float:
    """Label propagation on a 2-community stochastic block model; ablation
    ignores the edges (random guess). `cap` = number of nodes."""
    rng = _rng(seed)
    n = (int(cap) // 2) * 2
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    P = np.where(y[:, None] == y[None, :], 0.12, 0.02)
    A = (rng.random((n, n)) < P).astype(float)
    A = np.triu(A, 1)
    A = A + A.T
    seeded = np.zeros(n, dtype=bool)
    for c in (0, 1):
        seeded[rng.choice(np.where(y == c)[0], 3, replace=False)] = True
    if ablate:
        pred = rng.integers(0, 2, size=n)
    else:
        f = np.zeros(n)
        f[seeded & (y == 1)] = 1.0
        f[seeded & (y == 0)] = -1.0
        D = A.sum(1)
        Dinv = np.where(D > 0, 1.0 / D, 0.0)
        for _ in range(max(steps, 20)):
            nf = Dinv * (A @ f)
            nf[seeded] = f[seeded]
            f = nf
        pred = (f > 0).astype(int)
    return max(float((pred == y).mean()), float((1 - pred == y).mean()))


# family -> (score_fn, default_cap, scaling sweep)
FAMILIES = {
    "quantization": (vq_score, 8, [2, 4, 8, 16]),
    "classification": (clf_score, 200, [50, 100, 200, 400]),
    "representation": (repr_score, 16, [4, 8, 16, 32]),
    "generative": (gen_score, 6, [2, 4, 6, 10]),
    "optimization": (opt_score, 60, [20, 40, 80, 160]),
    "sequence": (seq_score, 400, [50, 150, 400, 1000]),
    "graph": (graph_score, 120, [40, 80, 160, 320]),
}


def main() -> None:
    variant = sys.argv[1] if len(sys.argv) > 1 else "main"
    family = sys.argv[2] if len(sys.argv) > 2 else "quantization"
    score, default_cap, scale_caps = FAMILIES.get(family, FAMILIES["quantization"])

    steps = int(os.environ.get("ATLAS_MAX_STEPS", "50"))
    seeds = [int(s) for s in os.environ.get("ATLAS_SEEDS", "1,2,3").split(",") if s]
    path = os.environ["ATLAS_METRICS_PATH"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    lines = []
    if variant == "ablation":
        for i, seed in enumerate(seeds):
            full = score(seed, steps, default_cap, False)
            abl = score(seed, steps, default_cap, True)
            lines.append({"step": i, "metrics": {"full": full, "ablated": abl, "contribution": full - abl}})
    elif variant == "scaling":
        for i, cap in enumerate(scale_caps):
            sc = float(np.mean([score(seed, steps, cap, False) for seed in seeds]))
            lines.append({"step": i, "metrics": {"score": sc, "size": float(cap)}})
    elif variant == "robustness":
        for i, seed in enumerate(range(1, 9)):
            lines.append({"step": i, "metrics": {"score": score(seed, steps, default_cap, False)}})
    else:
        for i, seed in enumerate(seeds):
            lines.append({"step": i, "metrics": {"score": score(seed, steps, default_cap, False)}})

    with open(path, "w", encoding="utf-8") as fh:
        for ln in lines:
            fh.write(json.dumps(ln) + "\n")
            print("step", ln["step"], {k: round(v, 4) for k, v in ln["metrics"].items()})


if __name__ == "__main__":
    main()
