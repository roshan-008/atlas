"""Scale tier: run N ideas through the real orchestrator with faked agents.

Usage: python -m bench.run_scale <N> [out_dir]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from bench.harness import make_scale_ideas, run_scale_one
from bench.metrics import format_report, summarise


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.cwd() / "bench_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    ideas = make_scale_ideas(n)
    print(f"[scale] generated {len(ideas)} labelled ideas; running...", flush=True)

    t0 = time.time()
    outcomes = []
    for i, idea in enumerate(ideas, 1):
        outcomes.append(run_scale_one(idea, scratch))
        if i % 250 == 0:
            dt = time.time() - t0
            print(f"[scale] {i}/{n}  ({i/dt:.1f} missions/s, {dt:.1f}s elapsed)", flush=True)
    dt = time.time() - t0

    s = summarise(outcomes)
    s["wall_seconds"] = dt
    s["throughput_per_s"] = n / dt

    (out_dir / "scale_outcomes.json").write_text(
        json.dumps([o.__dict__ for o in outcomes], indent=2), encoding="utf-8"
    )
    (out_dir / "scale_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    report = format_report(s, f"Scale tier — {n} ideas (real orchestrator, faked agents)")
    report += f"\n\n- Wall time: **{dt:.1f}s** ({n/dt:.1f} missions/s)\n"
    (out_dir / "scale_report.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()
