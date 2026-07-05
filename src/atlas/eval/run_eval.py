"""Three-condition, clean-subset evaluation with no invented benchmark data."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import TypeAdapter

from atlas.eval.retro_novelty.schema import ConditionRow, RetroCase


def load_eval(path: str | Path) -> tuple[list[RetroCase], list[ConditionRow]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = TypeAdapter(list[RetroCase]).validate_python(payload.get("cases", []))
    rows = TypeAdapter(list[ConditionRow]).validate_python(payload.get("rows", []))
    return cases, rows


def score_eval(cases: list[RetroCase], rows: list[ConditionRow]) -> dict:
    by_id = {case.case_id: case for case in cases}
    unknown = {row.case_id for row in rows} - by_id.keys()
    if unknown:
        raise ValueError(f"rows reference unknown cases: {', '.join(sorted(unknown))}")

    def summarize(selected: list[ConditionRow]) -> dict:
        if not selected:
            return {"n": 0}
        accuracy = sum(
            row.predicted_label == by_id[row.case_id].gold_label for row in selected
        ) / len(selected)
        prior = [row for row in selected if by_id[row.case_id].gold_label == "PRIOR_ART"]
        recalled = sum(
            bool(set(row.surfaced_paper_ids) & set(by_id[row.case_id].acceptable_paper_ids))
            for row in prior
        )
        citations = sum(len(row.cited_paper_ids) for row in selected)
        fabricated = sum(
            len(set(row.cited_paper_ids) - set(row.valid_paper_ids)) for row in selected
        )
        return {
            "n": len(selected),
            "verdict_accuracy": round(accuracy, 4),
            "prior_art_recall": round(recalled / len(prior), 4) if prior else None,
            "fabricated_citation_rate": round(fabricated / citations, 4)
            if citations
            else 0.0,
            "disagreement_rate": round(
                sum(row.researcher_reviewer_disagreed for row in selected)
                / len(selected),
                4,
            ),
            "gate_rejections": sum(row.gate_rejections for row in selected),
        }

    result: dict[str, dict] = {}
    for condition in ("prompted", "retrieval", "atlas"):
        condition_rows = [row for row in rows if row.condition == condition]
        result[condition] = {
            "clean": summarize(
                [row for row in condition_rows if by_id[row.case_id].clean]
            ),
            "full": summarize(condition_rows),
            "adversarial_subtle": summarize(
                [row for row in condition_rows if by_id[row.case_id].adversarial_subtle]
            ),
        }
    result["dataset"] = {
        "cases": len(cases),
        "clean_cases": sum(case.clean for case in cases),
        "controls": sum(case.control for case in cases),
        "contamination_protocol_valid": sum(case.clean for case in cases) >= 20,
    }
    return result


def render_table(scores: dict) -> str:
    lines = [
        "| Condition | Clean n | Accuracy | Recall | Fabricated citations |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in ("prompted", "retrieval", "atlas"):
        row = scores[condition]["clean"]
        if row["n"] == 0:
            lines.append(f"| {condition} | 0 | — | — | — |")
        else:
            lines.append(
                f"| {condition} | {row['n']} | {row['verdict_accuracy']:.3f} | "
                f"{row['prior_art_recall'] if row['prior_art_recall'] is not None else '—'} | "
                f"{row['fabricated_citation_rate']:.3f} |"
            )
    return "\n".join(lines)
