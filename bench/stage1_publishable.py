"""Publishable Stage-1 retention analysis from preserved live artifacts.

The input is the real arXiv/S2 pool from `bench/results/stage1_rerun/`.
This script does not fabricate rows or rerun APIs. It re-scores the artifact
under benchmark-hygiene variants:

1. original exact-id retention;
2. point-in-time exact-id retention;
3. point-in-time title-equivalent retention, for same-paper records that arrive
   through S2/OpenAlex/Crossref without an arXiv id.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from bench.gold_titles import title_equivalent
from bench.stage1_filter import CUTOFFS, RETENTION_BAR
from bench.stage2 import GROUND_TRUTH, Concept

_ARXIV_RE = re.compile(r"^(\d{2})(\d{2})\.\d+")


@dataclass(frozen=True, slots=True)
class CaseScore:
    idea_id: str
    cell: str
    pool_size: int
    strict_rank: int | None
    any_rank: int | None
    metric: str


def year_from_key(key: str) -> int | None:
    match = _ARXIV_RE.match(str(key))
    if not match:
        return None
    yy = int(match.group(1))
    return 2000 + yy if yy < 90 else 1900 + yy


def keep_point_in_time(concept: Concept, item: dict) -> bool:
    year = year_from_key(str(item.get("key", "")))
    return year is None or not concept.pub_year or year <= concept.pub_year


def item_matches(concept: Concept, item: dict, *, strict: bool, title_equiv: bool) -> bool:
    ids = set(concept.key_arxiv_ids if strict else concept.prior_art_ids)
    if str(item.get("key", "")) in ids:
        return True
    return title_equiv and title_equivalent(
        concept,
        str(item.get("title", "")),
        strict=strict,
    )


def rank_for(
    concept: Concept,
    pool: list[dict],
    *,
    strict: bool,
    point_in_time: bool,
    title_equiv: bool,
) -> int | None:
    rank = 0
    for item in pool:
        if point_in_time and not keep_point_in_time(concept, item):
            continue
        rank += 1
        if item_matches(concept, item, strict=strict, title_equiv=title_equiv):
            return rank
    return None


def score_rows(
    raw_rows: list[dict],
    *,
    metric: str,
    point_in_time: bool,
    title_equiv: bool,
) -> list[CaseScore]:
    concepts = {concept.idea_id: concept for concept in GROUND_TRUTH}
    scores = []
    for row in raw_rows:
        concept = concepts[row["idea_id"]]
        pool = list(row.get("pool") or [])
        scores.append(
            CaseScore(
                idea_id=concept.idea_id,
                cell=concept.cell,
                pool_size=len(pool),
                strict_rank=rank_for(
                    concept,
                    pool,
                    strict=True,
                    point_in_time=point_in_time,
                    title_equiv=title_equiv,
                ),
                any_rank=rank_for(
                    concept,
                    pool,
                    strict=False,
                    point_in_time=point_in_time,
                    title_equiv=title_equiv,
                ),
                metric=metric,
            )
        )
    return scores


def summarize(scores: list[CaseScore]) -> dict:
    strict = [row for row in scores if row.strict_rank is not None]
    any_rows = [row for row in scores if row.any_rank is not None]

    def curve(rows: list[CaseScore], attr: str) -> dict[str, float | None]:
        if not rows:
            return {str(cutoff): None for cutoff in CUTOFFS}
        return {
            str(cutoff): round(
                sum((getattr(row, attr) or 10**9) <= cutoff for row in rows) / len(rows),
                3,
            )
            for cutoff in CUTOFFS
        }

    strict_curve = curve(strict, "strict_rank")
    any_curve = curve(any_rows, "any_rank")
    return {
        "metric": scores[0].metric if scores else "unknown",
        "n_total": len(scores),
        "mean_pool_size": round(sum(row.pool_size for row in scores) / max(len(scores), 1), 1),
        "n_has_strict_target": len(strict),
        "n_has_any_target": len(any_rows),
        "retention_strict": strict_curve,
        "retention_any": any_curve,
        "strict_at_20": strict_curve["20"],
        "any_at_20": any_curve["20"],
        "strict_bar_cleared": strict_curve["20"] is not None and strict_curve["20"] >= RETENTION_BAR,
        "any_bar_cleared": any_curve["20"] is not None and any_curve["20"] >= RETENTION_BAR,
    }


def cell_breakdown(scores: list[CaseScore], *, cutoff: int = 20) -> list[dict]:
    """Per-cell (era x name-derivability) retention — the benchmark's core
    analytical claim, reported as the headline instead of buried in rows.

    Retention is computed over the has-target subset within each cell, and the
    subset size is reported next to it so a thin cell can't masquerade as a
    strong one."""
    cells = sorted({row.cell for row in scores})
    out = []
    for cell in cells:
        rows = [row for row in scores if row.cell == cell]
        strict = [row for row in rows if row.strict_rank is not None]
        any_rows = [row for row in rows if row.any_rank is not None]
        out.append(
            {
                "cell": cell,
                "n_total": len(rows),
                "n_has_strict_target": len(strict),
                "strict_at_cutoff": round(
                    sum((row.strict_rank or 10**9) <= cutoff for row in strict)
                    / len(strict), 3,
                ) if strict else None,
                "any_at_cutoff": round(
                    sum((row.any_rank or 10**9) <= cutoff for row in any_rows)
                    / len(any_rows), 3,
                ) if any_rows else None,
                "pool_miss_ids": [row.idea_id for row in rows if row.strict_rank is None],
            }
        )
    return out


def render_report(summaries: list[dict], scores_by_metric: dict[str, list[CaseScore]]) -> str:
    lines = [
        "# Stage 01–04 publishable benchmark snapshot",
        "",
        "Input artifact: `bench/results/stage1_rerun/stage1_rows.json` "
        "(preserved live arXiv/S2 retrieval pool).",
        "",
        "## Headline",
        "",
        "| Metric | Strict target present | strict@20 | any@20 | strict bar | any bar |",
        "|---|---:|---:|---:|---|---|",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary['metric']} | {summary['n_has_strict_target']}/{summary['n_total']} | "
            f"{summary['strict_at_20']:.3f} | {summary['any_at_20']:.3f} | "
            f"{'PASS' if summary['strict_bar_cleared'] else 'FAIL'} | "
            f"{'PASS' if summary['any_bar_cleared'] else 'FAIL'} |"
        )
    title_scores = scores_by_metric.get("point_in_time_title_equiv") or []
    if title_scores:
        lines.extend(
            [
                "",
                "## 2x2 cell breakdown (point-in-time, title-equivalent)",
                "",
                "The core analytical claim: retrieval failure concentrates by era x",
                "name-derivability, not uniformly.",
                "",
                "| Cell | n | has strict target | strict@20 | any@20 | pool misses |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for cell_row in cell_breakdown(title_scores):
            strict_val = (
                f"{cell_row['strict_at_cutoff']:.3f}"
                if cell_row["strict_at_cutoff"] is not None else "—"
            )
            any_val = (
                f"{cell_row['any_at_cutoff']:.3f}"
                if cell_row["any_at_cutoff"] is not None else "—"
            )
            miss_list = ", ".join(f"`{i}`" for i in cell_row["pool_miss_ids"]) or "none"
            lines.append(
                f"| {cell_row['cell']} | {cell_row['n_total']} | "
                f"{cell_row['n_has_strict_target']} | {strict_val} | {any_val} | "
                f"{miss_list} |"
            )
    point_scores = scores_by_metric["point_in_time_exact_id"]
    misses = [row for row in point_scores if row.strict_rank is not None and row.strict_rank > 20]
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Exact-id retention measures identifier linkage, not just literature recall.",
            "- Point-in-time scoring removes future arXiv records from retro-novelty evaluation.",
            "- Title-equivalent scoring counts the same real paper when provider metadata lacks arXiv externalIds.",
            "",
            "## Residual exact-id misses at N≤20 under point-in-time scoring",
            "",
        ]
    )
    lines.extend(
        [f"- `{row.idea_id}` ({row.cell}): strict rank {row.strict_rank}" for row in misses]
        or ["None."]
    )
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            "```bash",
            "PYTHONPATH=src:. .venv/bin/python -m bench.stage1_publishable",
            "```",
        ]
    )
    return "\n".join(lines)


def render_svg(summaries: list[dict]) -> str:
    width, height = 900, 360
    left, bottom = 82, 300
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<text x="80" y="34" font-family="Arial" font-size="20" font-weight="700">Stage 01–04 retention@20</text>',
        f'<line x1="{left}" y1="60" x2="{left}" y2="{bottom}" stroke="#111827"/>',
        f'<line x1="{left}" y1="{bottom}" x2="{width-40}" y2="{bottom}" stroke="#111827"/>',
    ]
    for tick in [0, 0.25, 0.5, 0.75, 0.95, 1.0]:
        y = bottom - tick * 220
        parts.append(f'<line x1="{left-5}" y1="{y:.1f}" x2="{width-40}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="24" y="{y+4:.1f}" font-family="Arial" font-size="12">{tick:.2f}</text>')
    parts.append(f'<line x1="{left}" y1="{bottom - 0.95 * 220:.1f}" x2="{width-40}" y2="{bottom - 0.95 * 220:.1f}" stroke="#dc2626" stroke-dasharray="6 4"/>')
    x = left + 42
    for summary in summaries:
        strict_h = (summary["strict_at_20"] or 0) * 220
        any_h = (summary["any_at_20"] or 0) * 220
        parts.append(f'<rect x="{x}" y="{bottom-strict_h:.1f}" width="46" height="{strict_h:.1f}" fill="#2563eb"/>')
        parts.append(f'<rect x="{x+54}" y="{bottom-any_h:.1f}" width="46" height="{any_h:.1f}" fill="#16a34a"/>')
        label = summary["metric"].replace("_", " ")
        parts.append(f'<text x="{x-10}" y="{bottom+24}" font-family="Arial" font-size="11">{label}</text>')
        parts.append(f'<text x="{x}" y="{bottom-strict_h-6:.1f}" font-family="Arial" font-size="11">{summary["strict_at_20"]:.3f}</text>')
        parts.append(f'<text x="{x+54}" y="{bottom-any_h-6:.1f}" font-family="Arial" font-size="11">{summary["any_at_20"]:.3f}</text>')
        x += 245
    parts.append('<rect x="690" y="74" width="14" height="14" fill="#2563eb"/><text x="710" y="86" font-family="Arial" font-size="12">strict@20</text>')
    parts.append('<rect x="690" y="98" width="14" height="14" fill="#16a34a"/><text x="710" y="110" font-family="Arial" font-size="12">any@20</text>')
    parts.append('<line x1="690" y1="128" x2="704" y2="128" stroke="#dc2626" stroke-dasharray="6 4"/><text x="710" y="132" font-family="Arial" font-size="12">0.95 bar</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    args = sys.argv[1:]
    in_path = Path(args[0]) if args and not args[0].startswith("-") else Path("bench/results/stage1_rerun/stage1_rows.json")
    out_dir = Path(args[1]) if len(args) > 1 and not args[1].startswith("-") else Path("bench/results/stage1_publishable")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = json.loads(in_path.read_text(encoding="utf-8"))
    variants = [
        ("original_exact_id", False, False),
        ("point_in_time_exact_id", True, False),
        ("point_in_time_title_equiv", True, True),
    ]
    scores_by_metric = {
        name: score_rows(raw_rows, metric=name, point_in_time=pit, title_equiv=title)
        for name, pit, title in variants
    }
    summaries = [summarize(scores_by_metric[name]) for name, *_ in variants]
    (out_dir / "stage1_publishable_summary.json").write_text(
        json.dumps(
            {
                "input": str(in_path),
                "summaries": summaries,
                "cell_breakdown": cell_breakdown(
                    scores_by_metric["point_in_time_title_equiv"]
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "stage1_publishable_rows.json").write_text(
        json.dumps({k: [asdict(row) for row in v] for k, v in scores_by_metric.items()}, indent=2),
        encoding="utf-8",
    )
    report = render_report(summaries, scores_by_metric)
    (out_dir / "stage1_publishable_report.md").write_text(report + "\n", encoding="utf-8")
    (out_dir / "stage1_retention_at20.svg").write_text(render_svg(summaries), encoding="utf-8")
    print(report)
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
