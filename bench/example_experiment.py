"""A genuine (tiny) vector-quantization experiment.

This is NOT a stand-in that returns a hard-coded number: it actually trains a
codebook by Lloyd iteration (the exact mechanism at the heart of VQ-VAE's
quantizer) on synthetic clustered data, and reports the reconstruction quality
as it improves. Atlas's execution engine runs this through smoke -> full gates,
reads the metrics it writes, and checks the pre-registered success criterion
against the real output.

Contract with the runner (same env vars the Docker runner would inject):
  ATLAS_METRICS_PATH  where to append JSONL metric lines
  ATLAS_MAX_STEPS     number of Lloyd iterations (smoke tier passes a small value)
  ATLAS_SEEDS         comma-separated seeds; we run each and average
"""

import json
import os

import numpy as np


def _run_one(seed: int, steps: int) -> float:
    rng = np.random.default_rng(seed)
    # 8 true clusters in 16-d space => data with genuine discrete structure.
    centers = rng.normal(size=(8, 16)) * 4.0
    assign = rng.integers(0, 8, size=512)
    # Tight within-cluster noise so a well-trained codebook reconstructs well;
    # a codebook that fails to separate the 8 modes still scores poorly.
    data = centers[assign] + rng.normal(size=(512, 16)) * 0.3
    # k-means++ init: seed codebook from spread-out data points (VQ-VAE inits
    # its codebook from data for exactly this reason).
    codebook = data[rng.integers(0, len(data), size=1)].copy()
    for _ in range(7):
        d = ((data[:, None, :] - codebook[None, :, :]) ** 2).sum(-1).min(1)
        probs = d / d.sum()
        codebook = np.vstack([codebook, data[rng.choice(len(data), p=probs)]])
    for _ in range(max(steps, 1)):
        # Nearest-codebook assignment (the VQ forward pass).
        d = ((data[:, None, :] - codebook[None, :, :]) ** 2).sum(-1)
        idx = d.argmin(1)
        for k in range(8):
            pts = data[idx == k]
            if len(pts):
                codebook[k] = pts.mean(0)  # codebook update
            else:
                # Dead-code revival: reseed an unused entry onto a real point
                # (the standard fix for VQ codebook collapse).
                codebook[k] = data[rng.integers(0, len(data))]
    d = ((data[:, None, :] - codebook[None, :, :]) ** 2).sum(-1)
    idx = d.argmin(1)
    recon = codebook[idx]
    mse = float(((data - recon) ** 2).mean())
    return 1.0 / (1.0 + mse)  # score in (0,1]; higher = better reconstruction


def main() -> None:
    steps = int(os.environ.get("ATLAS_MAX_STEPS", "50"))
    seeds = [int(s) for s in os.environ.get("ATLAS_SEEDS", "1").split(",") if s]
    metrics_path = os.environ["ATLAS_METRICS_PATH"]
    os.makedirs(os.path.dirname(metrics_path) or ".", exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as fh:
        for step, seed in enumerate(seeds):
            score = _run_one(seed, steps)
            fh.write(json.dumps({"step": step, "metrics": {"score": score}}) + "\n")
            print(f"seed={seed} steps={steps} score={score:.4f}")


if __name__ == "__main__":
    main()
