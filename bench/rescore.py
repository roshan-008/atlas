"""Deterministic re-score of the persisted n=37 four-arm traces.

Why this exists: canonicalization outcome is a PURE function of
``generated_canonical_terms`` (stored in every trace) + ground truth + the
taxonomy. So when a taxonomy-completeness bug is found *after* a multi-hour LLM
run, we do NOT re-run the LLM — we re-classify the stored terms. This script is
that re-classifier, kept in-repo so the corrected numbers are reproducible.

The one correction applied here vs. the live run: ``layer normalization`` /
``batch normalization`` were absent from the taxonomy, so ``batchnorm`` (model
answered "Layer Normalization" — a real, ubiquitous technique it confused for
the adjacent one) was mislabeled ``invented`` instead of ``related``. Adding
those entries (see taxonomy.py) fixes it uniformly across all arms. The fix
*reduces* a false-invented, i.e. makes the invented-rate more conservative, not
more favorable to any hypothesis — direction disclosed on purpose.

Usage:  PYTHONPATH=src:. python -m bench.rescore [results_dir]
        (default results_dir = bench/results/n37_2x2)
Writes ``rescored_summary.json`` next to the traces and prints the tables.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from bench.stage2 import GROUND_TRUTH, classify_canonicalization

ARMS = ("single", "multipass", "hyde", "verify")
CELLS = ("old/derivable", "old/coined", "recent/derivable", "recent/coined")
OUTCOMES = ("correct_canonical", "correct_alias", "related", "invented", "empty")
GT = {c.idea_id: c for c in GROUND_TRUTH}


def _load(arm_dir: Path) -> list[dict]:
    trace = json.loads((arm_dir / "stage2_trace.json").read_text())
    for t in trace:
        t["rescored_outcome"] = classify_canonicalization(
            GT[t["idea_id"]], t["generated_canonical_terms"]
        )
    return trace


def _any_hit(t: dict, key: str) -> bool:
    v = t.get(key)
    if isinstance(v, dict):
        return any(v.values())
    return bool(v)


def rescore(root: Path) -> dict:
    arms = {a: _load(root / a) for a in ARMS}
    n = len(arms["single"])
    summary: dict = {"n": n, "arms": {}, "cells_2x2": {}, "label_changes": []}

    for a, trace in arms.items():
        dist = {o: sum(t["rescored_outcome"] == o for t in trace) for o in OUTCOMES}
        recognized = dist["correct_canonical"] + dist["correct_alias"]
        summary["arms"][a] = {
            "outcomes": dist,
            "recognized": recognized,
            "recall_strict": sum(_any_hit(t, "prior_art_strict_id_hit_at_k") for t in trace),
            "recall_any": sum(_any_hit(t, "prior_art_any_id_hit_at_k") for t in trace),
            "recall_title": sum(_any_hit(t, "prior_art_title_hit_at_k") for t in trace),
        }
        for t in trace:
            if t["rescored_outcome"] != t["canonicalization_outcome"]:
                summary["label_changes"].append(
                    {"arm": a, "idea_id": t["idea_id"],
                     "from": t["canonicalization_outcome"], "to": t["rescored_outcome"],
                     "generated": t["generated_canonical_terms"]}
                )

    for cell in CELLS:
        ids = [t["idea_id"] for t in arms["single"] if t["cell"] == cell]
        row = {"n": len(ids), "invented": {}}
        for a, trace in arms.items():
            row["invented"][a] = sum(
                t["rescored_outcome"] == "invented" for t in trace if t["cell"] == cell
            )
        summary["cells_2x2"][cell] = row

    # verify gate metrics (gate-level, held separate from outcome flips)
    vtrace = arms["verify"]
    sing = {t["idea_id"]: t["rescored_outcome"] for t in arms["single"]}
    correct = {i for i, o in sing.items() if o.startswith("correct")}
    invented = {i for i, o in sing.items() if o == "invented"}
    dec_total = sum(len(t.get("verify_decisions") or []) for t in vtrace)
    dec_disc = sum(t["verify_n_discarded"] for t in vtrace)
    summary["verify_gate"] = {
        "per_query_decisions": dec_total,
        "discarded": dec_disc,
        "fallback_fired_concepts": sum(bool(t["verify_fallback_fired"]) for t in vtrace),
        "fallback_on_invented_true_pos": sorted(
            t["idea_id"] for t in vtrace if t["verify_fallback_fired"] and t["idea_id"] in invented
        ),
        "fallback_on_correct_false_pos": sorted(
            t["idea_id"] for t in vtrace if t["verify_fallback_fired"] and t["idea_id"] in correct
        ),
        "n_invented": len(invented),
    }
    return summary


def _print(s: dict) -> None:
    n = s["n"]
    print(f"=== OUTCOME DISTRIBUTION (n={n}, re-scored) ===")
    print(f"{'arm':10}{'canon':>7}{'alias':>7}{'related':>9}{'INVENT':>8}{'empty':>7}  recognized")
    for a in ARMS:
        d = s["arms"][a]["outcomes"]; rec = s["arms"][a]["recognized"]
        print(f"{a:10}{d['correct_canonical']:7}{d['correct_alias']:7}"
              f"{d['related']:9}{d['invented']:8}{d['empty']:7}  {rec}/{n} = {rec/n:.2f}")
    print("\n=== 2x2 INVENTED-RATE PER CELL ===")
    print("cell".ljust(18) + "".join(a.rjust(11) for a in ARMS))
    for cell in CELLS:
        row = s["cells_2x2"][cell]; nc = row["n"]
        cells = [f"{row['invented'][a]}/{nc}={row['invented'][a]/nc:.2f}".rjust(11) for a in ARMS]
        print(cell.ljust(18) + "".join(cells))
    print("\n=== RECALL@20 ===")
    for a in ARMS:
        d = s["arms"][a]
        print(f"{a:10} strict={d['recall_strict']:2}/{n}  any={d['recall_any']:2}/{n}  title={d['recall_title']:2}/{n}")
    g = s["verify_gate"]
    print("\n=== VERIFY GATE (gate-level) ===")
    print(f"decisions={g['per_query_decisions']} discarded={g['discarded']} "
          f"fallback_concepts={g['fallback_fired_concepts']}")
    print(f"sensitivity: {len(g['fallback_on_invented_true_pos'])}/{g['n_invented']} "
          f"invented caught {g['fallback_on_invented_true_pos']}")
    print(f"specificity: {len(g['fallback_on_correct_false_pos'])} false discards on correct "
          f"{g['fallback_on_correct_false_pos']}")
    print("\n=== LABEL CHANGES FROM TAXONOMY FIX ===")
    for c in s["label_changes"]:
        print(f"{c['arm']:10} {c['idea_id']:22} {c['from']} -> {c['to']}  {c['generated']}")


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results" / "n37_2x2"
    summary = rescore(root)
    (root / "rescored_summary.json").write_text(json.dumps(summary, indent=2))
    _print(summary)
    print(f"\nwrote {root / 'rescored_summary.json'}")


if __name__ == "__main__":
    main()
