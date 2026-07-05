#!/usr/bin/env python3
"""A genuinely parametrized VQ experiment — one real computation per branch.

All variants train a vector-quantization codebook by Lloyd iteration (the
mechanism inside VQ-VAE's quantizer) on synthetic data with real discrete
structure, and report reconstruction quality score = 1/(1+MSE) in (0,1].

  main        full method (k-means++ init + dead-code revival), K=8
  ablation    remove those two components -> codebook collapse -> score falls,
              reported next to the full score so the contribution is visible
  scaling     sweep codebook size K in {2,4,8,16} -> a real capacity curve
  robustness  fix the method, sweep 8 seeds -> mean and spread

Metrics are appended as JSONL to ATLAS_METRICS_PATH; the runner reads them back.
"""
import json
import os
import sys

import numpy as np


def vq_score(seed: int, steps: int, K: int = 8, revive: bool = True, kpp: bool = True, noise: float = 0.3) -> float:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(8, 16)) * 4.0
    assign = rng.integers(0, 8, size=512)
    data = centers[assign] + rng.normal(size=(512, 16)) * noise
    if kpp:
        codebook = data[rng.integers(0, len(data), size=1)].copy()
        while len(codebook) < K:
            d = ((data[:, None, :] - codebook[None, :, :]) ** 2).sum(-1).min(1)
            p = d / d.sum()
            codebook = np.vstack([codebook, data[rng.choice(len(data), p=p)]])
    else:
        codebook = rng.normal(size=(K, 16))  # naive init, no spread
    for _ in range(max(steps, 1)):
        d = ((data[:, None, :] - codebook[None, :, :]) ** 2).sum(-1)
        idx = d.argmin(1)
        for k in range(K):
            pts = data[idx == k]
            if len(pts):
                codebook[k] = pts.mean(0)
            elif revive:
                codebook[k] = data[rng.integers(0, len(data))]  # dead-code revival
    d = ((data[:, None, :] - codebook[None, :, :]) ** 2).sum(-1)
    idx = d.argmin(1)
    mse = float(((data - codebook[idx]) ** 2).mean())
    return 1.0 / (1.0 + mse)


def main() -> None:
    variant = sys.argv[1] if len(sys.argv) > 1 else "main"
    steps = int(os.environ.get("ATLAS_MAX_STEPS", "50"))
    seeds = [int(s) for s in os.environ.get("ATLAS_SEEDS", "1,2,3").split(",") if s]
    path = os.environ["ATLAS_METRICS_PATH"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    lines = []
    if variant == "ablation":
        for i, seed in enumerate(seeds):
            full = vq_score(seed, steps, K=8, revive=True, kpp=True)
            abl = vq_score(seed, steps, K=8, revive=False, kpp=False)
            lines.append({"step": i, "metrics": {"full": full, "ablated": abl, "contribution": full - abl}})
    elif variant == "scaling":
        for i, K in enumerate([2, 4, 8, 16]):
            sc = float(np.mean([vq_score(seed, steps, K=K) for seed in seeds]))
            lines.append({"step": i, "metrics": {"score": sc, "codebook_size": float(K)}})
    elif variant == "robustness":
        for i, seed in enumerate(range(1, 9)):
            lines.append({"step": i, "metrics": {"score": vq_score(seed, steps, K=8)}})
    else:
        for i, seed in enumerate(seeds):
            lines.append({"step": i, "metrics": {"score": vq_score(seed, steps, K=8)}})

    with open(path, "w", encoding="utf-8") as fh:
        for ln in lines:
            fh.write(json.dumps(ln) + "\n")
            print("step", ln["step"], {k: round(v, 4) for k, v in ln["metrics"].items()})


if __name__ == "__main__":
    main()
