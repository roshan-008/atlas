"""Small live-provider smoke benchmark for Atlas retrieval.

This is intentionally not a giant sweep. Its job is to prove that Atlas can hit
real scholarly metadata providers without an S2 key and leave behind a compact,
reviewable artifact:

* arXiv for fresh ML preprints;
* OpenAlex for broad scholarly graph/metadata coverage;
* Crossref for DOI metadata fallback.

The benchmark records availability, latency, returned candidates, identifier
coverage and example titles. Provider failures are reported as data, not hidden.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import httpx

from atlas.retrieval.search import (
    Candidate,
    search_arxiv,
    search_crossref,
    search_openalex,
)


DEFAULT_QUERIES = (
    "graph neural network",
    "dropout neural networks",
    "retrieval augmented generation",
)


SearchFn = Callable[..., list[Candidate]]


@dataclass(frozen=True, slots=True)
class ProviderCase:
    query: str
    provider: str
    ok: bool
    latency_ms: float
    n_results: int
    n_with_arxiv_id: int
    n_with_doi: int
    n_with_abstract: int
    top_titles: tuple[str, ...]
    error: str | None = None


def _providers() -> dict[str, SearchFn]:
    return {
        "arxiv": search_arxiv,
        "openalex": search_openalex,
        "crossref": search_crossref,
    }


def run_provider_smoke(
    *,
    queries: tuple[str, ...] = DEFAULT_QUERIES,
    max_results: int = 5,
    timeout: float = 20.0,
) -> list[ProviderCase]:
    rows: list[ProviderCase] = []
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for query in queries:
            for provider, search_fn in _providers().items():
                started = time.perf_counter()
                try:
                    candidates = search_fn(query, max_results=max_results, client=client)
                    latency_ms = (time.perf_counter() - started) * 1000
                    rows.append(_case(query, provider, True, latency_ms, candidates))
                except Exception as exc:  # noqa: BLE001 - benchmark records failures
                    latency_ms = (time.perf_counter() - started) * 1000
                    rows.append(
                        ProviderCase(
                            query=query,
                            provider=provider,
                            ok=False,
                            latency_ms=round(latency_ms, 1),
                            n_results=0,
                            n_with_arxiv_id=0,
                            n_with_doi=0,
                            n_with_abstract=0,
                            top_titles=(),
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
    return rows


def summarize(rows: list[ProviderCase]) -> dict:
    by_provider: dict[str, list[ProviderCase]] = {}
    for row in rows:
        by_provider.setdefault(row.provider, []).append(row)

    provider_summary = {}
    for provider, provider_rows in sorted(by_provider.items()):
        ok_rows = [row for row in provider_rows if row.ok]
        latencies = [row.latency_ms for row in ok_rows]
        provider_summary[provider] = {
            "ok": sum(row.ok for row in provider_rows),
            "total": len(provider_rows),
            "availability": round(sum(row.ok for row in provider_rows) / len(provider_rows), 3),
            "mean_latency_ms": round(statistics.mean(latencies), 1) if latencies else None,
            "median_latency_ms": round(statistics.median(latencies), 1) if latencies else None,
            "total_results": sum(row.n_results for row in provider_rows),
            "arxiv_id_coverage": _coverage(provider_rows, "n_with_arxiv_id"),
            "doi_coverage": _coverage(provider_rows, "n_with_doi"),
            "abstract_coverage": _coverage(provider_rows, "n_with_abstract"),
            "errors": [row.error for row in provider_rows if row.error],
        }

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "queries": sorted({row.query for row in rows}),
        "max_results_per_query_provider": max((row.n_results for row in rows), default=0),
        "providers": provider_summary,
        "all_provider_calls_ok": all(row.ok for row in rows),
    }


def render_report(summary: dict, rows: list[ProviderCase]) -> str:
    lines = [
        "# Live provider smoke benchmark",
        "",
        "This smoke benchmark exercises Atlas's no-key scholarly metadata stack on",
        "real provider responses. It is intentionally small: its purpose is API",
        "health, identifier coverage and reproducibility, not a claim of retrieval",
        "quality.",
        "",
        "## Provider summary",
        "",
        "| Provider | Availability | Mean latency | Results | arXiv ID coverage | DOI coverage | Abstract coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for provider, stats in summary["providers"].items():
        mean_latency = (
            f"{stats['mean_latency_ms']:.1f} ms"
            if stats["mean_latency_ms"] is not None
            else "n/a"
        )
        lines.append(
            f"| {provider} | {stats['ok']}/{stats['total']} | {mean_latency} | "
            f"{stats['total_results']} | {stats['arxiv_id_coverage']:.3f} | "
            f"{stats['doi_coverage']:.3f} | {stats['abstract_coverage']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Per-query detail",
            "",
            "| Query | Provider | OK | Latency | Results | Top title | Error |",
            "|---|---|---:|---:|---:|---|---|",
        ]
    )
    for row in rows:
        title = row.top_titles[0] if row.top_titles else ""
        safe_title = title.replace("|", "\\|")
        error = (row.error or "").replace("|", "\\|")
        lines.append(
            f"| {row.query} | {row.provider} | {'yes' if row.ok else 'no'} | "
            f"{row.latency_ms:.1f} ms | {row.n_results} | {safe_title} | {error} |"
        )

    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            "```bash",
            "PYTHONPATH=src:. .venv/bin/python -m bench.provider_smoke --max-results 5",
            "```",
        ]
    )
    return "\n".join(lines)


def render_svg(summary: dict) -> str:
    width, height = 820, 340
    left, bottom = 78, 280
    providers = list(summary["providers"].items())
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="72" y="34" font-family="Arial" font-size="20" font-weight="700">Live scholarly provider smoke</text>',
        f'<line x1="{left}" y1="62" x2="{left}" y2="{bottom}" stroke="#111827"/>',
        f'<line x1="{left}" y1="{bottom}" x2="{width-42}" y2="{bottom}" stroke="#111827"/>',
    ]
    for tick in [0, 0.25, 0.5, 0.75, 1.0]:
        y = bottom - tick * 200
        parts.append(f'<line x1="{left-5}" y1="{y:.1f}" x2="{width-42}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="24" y="{y+4:.1f}" font-family="Arial" font-size="12">{tick:.2f}</text>')

    x = left + 50
    colors = {
        "availability": "#2563eb",
        "arxiv_id_coverage": "#7c3aed",
        "doi_coverage": "#16a34a",
        "abstract_coverage": "#ea580c",
    }
    for provider, stats in providers:
        for idx, metric in enumerate(colors):
            value = float(stats[metric])
            h = value * 200
            parts.append(
                f'<rect x="{x + idx * 34}" y="{bottom - h:.1f}" width="24" height="{h:.1f}" fill="{colors[metric]}"/>'
            )
        parts.append(f'<text x="{x-6}" y="{bottom+24}" font-family="Arial" font-size="12">{provider}</text>')
        x += 210

    legend_x = width - 228
    legend_y = 72
    for idx, (metric, color) in enumerate(colors.items()):
        y = legend_y + idx * 24
        label = metric.replace("_", " ")
        parts.append(f'<rect x="{legend_x}" y="{y}" width="14" height="14" fill="{color}"/>')
        parts.append(f'<text x="{legend_x+20}" y="{y+12}" font-family="Arial" font-size="12">{label}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _case(
    query: str,
    provider: str,
    ok: bool,
    latency_ms: float,
    candidates: list[Candidate],
) -> ProviderCase:
    return ProviderCase(
        query=query,
        provider=provider,
        ok=ok,
        latency_ms=round(latency_ms, 1),
        n_results=len(candidates),
        n_with_arxiv_id=sum(candidate.arxiv_key() is not None for candidate in candidates),
        n_with_doi=sum(candidate.doi is not None for candidate in candidates),
        n_with_abstract=sum(bool(candidate.abstract) for candidate in candidates),
        top_titles=tuple(candidate.title for candidate in candidates[:3] if candidate.title),
    )


def _coverage(rows: list[ProviderCase], field: str) -> float:
    denom = sum(row.n_results for row in rows)
    if denom == 0:
        return 0.0
    return round(sum(getattr(row, field) for row in rows) / denom, 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", nargs="?", default="bench/results/provider_smoke")
    parser.add_argument("--max-results", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--query", action="append", dest="queries")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    queries = tuple(args.queries) if args.queries else DEFAULT_QUERIES
    rows = run_provider_smoke(
        queries=queries,
        max_results=args.max_results,
        timeout=args.timeout,
    )
    summary = summarize(rows)

    (out_dir / "provider_smoke_rows.json").write_text(
        json.dumps([asdict(row) for row in rows], indent=2),
        encoding="utf-8",
    )
    (out_dir / "provider_smoke_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    (out_dir / "provider_smoke_report.md").write_text(
        render_report(summary, rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "provider_smoke.svg").write_text(render_svg(summary), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"wrote {out_dir / 'provider_smoke_report.md'}")


if __name__ == "__main__":
    main()
