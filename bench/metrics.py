"""Confusion matrix + accuracy reporting for benchmark outcomes."""

from __future__ import annotations

from collections import Counter, defaultdict

from bench.harness import NO_PRIOR_ART, PRIOR_ART, RunOutcome

LABELS = (PRIOR_ART, NO_PRIOR_ART)


def confusion(outcomes: list[RunOutcome]) -> dict:
    """2x2 confusion (+ ERROR bucket) over the mission-level label."""
    m: dict[tuple[str, str], int] = defaultdict(int)
    for o in outcomes:
        m[(o.label, o.predicted)] += 1
    return dict(m)


def summarise(outcomes: list[RunOutcome]) -> dict:
    total = len(outcomes)
    errors = [o for o in outcomes if o.predicted == "ERROR"]
    retrieval_failed = [o for o in outcomes if o.predicted == "RETRIEVAL_FAILED"]
    excluded = {"ERROR", "RETRIEVAL_FAILED"}
    valid = [o for o in outcomes if o.predicted not in excluded]
    correct = [o for o in valid if o.predicted == o.label]

    # Treat "prior art exists" as the positive class.
    tp = sum(1 for o in valid if o.label == PRIOR_ART and o.predicted == PRIOR_ART)
    fn = sum(1 for o in valid if o.label == PRIOR_ART and o.predicted == NO_PRIOR_ART)
    fp = sum(1 for o in valid if o.label == NO_PRIOR_ART and o.predicted == PRIOR_ART)
    tn = sum(1 for o in valid if o.label == NO_PRIOR_ART and o.predicted == NO_PRIOR_ART)

    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) and precision == precision and recall == recall
          else float("nan"))

    per_cat = defaultdict(lambda: [0, 0])  # category -> [correct, total]
    for o in valid:
        per_cat[o.category][1] += 1
        if o.predicted == o.label:
            per_cat[o.category][0] += 1

    return {
        "total": total,
        "errors": len(errors),
        "retrieval_failed": len(retrieval_failed),
        "error_samples": [(o.idea_id, o.category, o.error) for o in errors[:10]],
        "accuracy": len(correct) / len(valid) if valid else float("nan"),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "per_category": {k: {"correct": v[0], "total": v[1]} for k, v in per_cat.items()},
        "predicted_dist": dict(Counter(o.predicted for o in outcomes)),
        "label_dist": dict(Counter(o.label for o in outcomes)),
    }


def format_report(s: dict, title: str) -> str:
    L = [f"# {title}", ""]
    L.append(f"- Ideas run: **{s['total']}**")
    L.append(f"- Pipeline errors/crashes: **{s['errors']}**")
    if s.get("retrieval_failed"):
        L.append(f"- Excluded (retrieval failed — timeout/rate-limit): **{s['retrieval_failed']}**")
    acc = s["accuracy"]
    L.append(f"- Accuracy (non-error): **{acc:.4f}**" if acc == acc else "- Accuracy: n/a")
    L.append(f"- Precision / Recall / F1 (prior-art = positive): "
             f"**{s['precision']:.4f} / {s['recall']:.4f} / {s['f1']:.4f}**")
    L += ["", "## Confusion matrix (label \\ predicted)", ""]
    L += ["| label \\ pred | PRIOR_ART | NO_PRIOR_ART |",
          "|---|---|---|",
          f"| **PRIOR_ART** (TP/FN) | {s['tp']} | {s['fn']} |",
          f"| **NO_PRIOR_ART** (FP/TN) | {s['fp']} | {s['tn']} |"]
    L += ["", "## Per-category accuracy", "", "| category | correct | total | acc |", "|---|---|---|---|"]
    for cat, d in sorted(s["per_category"].items()):
        a = d["correct"] / d["total"] if d["total"] else float("nan")
        L.append(f"| {cat} | {d['correct']} | {d['total']} | {a:.3f} |")
    L += ["", f"- Predicted distribution: `{s['predicted_dist']}`",
          f"- Label distribution: `{s['label_dist']}`"]
    if s["errors"]:
        L += ["", "## Error samples", ""]
        for iid, cat, err in s["error_samples"]:
            L.append(f"- `{iid}` ({cat}): {err}")
    return "\n".join(L)
