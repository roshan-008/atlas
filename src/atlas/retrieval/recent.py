"""Recent-literature discovery.

Prior-art search asks: "was this already done before a date cap?" Recent-paper
search asks the complementary question: "what changed near the frontier in a
fresh time window?" Atlas supports both because scientific work needs both:
retro-novelty discipline and current-awareness.
"""

from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from atlas.retrieval.search import (
    Candidate,
    search_arxiv,
    search_crossref,
    search_openalex,
)


@dataclass(frozen=True, slots=True)
class RecentPaper:
    candidate: Candidate
    rank: int
    score: float
    published_date: str
    age_days: int
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProviderReceipt:
    provider: str
    ok: bool
    n_results: int
    error: str | None = None


@dataclass(frozen=True, slots=True)
class RecentReport:
    query: str
    since: str
    until: str
    window_days: int
    pool_size: int
    returned: int
    provider_receipts: tuple[ProviderReceipt, ...]
    papers: tuple[RecentPaper, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_recent_papers(
    query: str,
    *,
    days: int = 30,
    top_k: int = 10,
    per_provider: int = 20,
    until: date | None = None,
    client: httpx.Client | None = None,
) -> RecentReport:
    """Search no-key providers and return freshness-ranked recent papers."""

    until = until or datetime.now(timezone.utc).date()
    since = until - timedelta(days=days)
    query = query.strip()
    if not query:
        raise ValueError("query must not be blank")
    if days <= 0:
        raise ValueError("days must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    owns_client = client is None
    client = client or httpx.Client(timeout=60.0, follow_redirects=True)
    try:
        pool: dict[str, Candidate] = {}
        receipts: list[ProviderReceipt] = []
        provider_calls = (
            ("arxiv", _search_recent_arxiv),
            ("openalex", _search_recent_openalex),
            ("crossref", _search_recent_crossref),
        )
        for provider, search_fn in provider_calls:
            try:
                candidates = search_fn(
                    query,
                    per_provider=per_provider,
                    since=since,
                    until=until,
                    client=client,
                )
                receipts.append(ProviderReceipt(provider, True, len(candidates)))
            except Exception as exc:  # noqa: BLE001 - reported as provider receipt
                receipts.append(ProviderReceipt(provider, False, 0, f"{type(exc).__name__}: {exc}"))
                continue
            for candidate in candidates:
                published = parse_published_date(candidate.published)
                if published is None or published < since or published > until:
                    continue
                pool.setdefault(_dedupe_key(candidate), candidate)

        relevant = [
            candidate
            for candidate in pool.values()
            if is_query_relevant(candidate, query)
        ]
        ranked = rank_recent_papers(
            relevant,
            since=since,
            until=until,
            top_k=top_k,
            query=query,
        )
        return RecentReport(
            query=query,
            since=since.isoformat(),
            until=until.isoformat(),
            window_days=days,
            pool_size=len(pool),
            returned=len(ranked),
            provider_receipts=tuple(receipts),
            papers=tuple(ranked),
        )
    finally:
        if owns_client:
            client.close()


def rank_recent_papers(
    candidates: list[Candidate],
    *,
    since: date,
    until: date,
    top_k: int,
    query: str = "",
) -> list[RecentPaper]:
    window = max((until - since).days, 1)
    terms = _query_terms(query)
    rows: list[RecentPaper] = []
    for candidate in candidates:
        published = parse_published_date(candidate.published)
        if published is None:
            continue
        age_days = max((until - published).days, 0)
        freshness = max(0.0, 1.0 - min(age_days, window) / window)
        relevance = _query_relevance(candidate, terms, query)
        reasons = _reasons(candidate, age_days)
        score = freshness
        score += 0.35 * relevance
        if candidate.arxiv_key():
            score += 0.18
        if candidate.doi:
            score += 0.14
        if candidate.abstract:
            score += 0.08
        if candidate.source == "openalex":
            score += 0.04  # broad scholarly graph metadata
        rows.append(
            RecentPaper(
                candidate=candidate,
                rank=0,
                score=round(score, 4),
                published_date=published.isoformat(),
                age_days=age_days,
                reasons=tuple(reasons),
            )
        )
    ordered = sorted(
        rows,
        key=lambda row: (
            row.score,
            row.published_date,
            row.candidate.title.lower(),
        ),
        reverse=True,
    )[:top_k]
    return [
        RecentPaper(
            candidate=row.candidate,
            rank=index,
            score=row.score,
            published_date=row.published_date,
            age_days=row.age_days,
            reasons=row.reasons,
        )
        for index, row in enumerate(ordered, 1)
    ]


def render_recent_report(report: RecentReport) -> str:
    lines = [
        "# Recent literature report",
        "",
        f"- Query: `{report.query}`",
        f"- Window: `{report.since}` → `{report.until}` ({report.window_days} days)",
        f"- Pool size: `{report.pool_size}`",
        f"- Returned: `{report.returned}`",
        "",
        "## Provider receipts",
        "",
        "| Provider | OK | Results | Error |",
        "|---|---:|---:|---|",
    ]
    for receipt in report.provider_receipts:
        error = (receipt.error or "").replace("|", "\\|")
        lines.append(
            f"| {receipt.provider} | {'yes' if receipt.ok else 'no'} | {receipt.n_results} | {error} |"
        )
    lines.extend(
        [
            "",
            "## Fresh papers",
            "",
            "| Rank | Paper | Date | Age | Source | IDs | Score | Why surfaced |",
            "|---:|---|---:|---:|---|---|---:|---|",
        ]
    )
    for paper in report.papers:
        candidate = paper.candidate
        ids = _ids(candidate).replace("|", "\\|")
        title = candidate.title.replace("|", "\\|")
        reasons = ", ".join(paper.reasons).replace("|", "\\|")
        lines.append(
            f"| {paper.rank} | {title} | {paper.published_date} | {paper.age_days}d | "
            f"{candidate.source} | {ids} | {paper.score:.3f} | {reasons} |"
        )
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            "```bash",
            f'PYTHONPATH=src:. .venv/bin/python -m atlas.cli recent "{report.query}" --days {report.window_days}',
            "```",
        ]
    )
    return "\n".join(lines)


def render_recent_svg(report: RecentReport) -> str:
    width, height = 900, 320
    left, bottom = 72, 260
    papers = report.papers[:10]
    max_score = max((paper.score for paper in papers), default=1.0)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="64" y="34" font-family="Arial" font-size="20" font-weight="700">Recent literature frontier</text>',
        f'<text x="64" y="56" font-family="Arial" font-size="12" fill="#475569">{html.escape(report.query)} · {report.since} → {report.until}</text>',
        f'<line x1="{left}" y1="76" x2="{left}" y2="{bottom}" stroke="#111827"/>',
        f'<line x1="{left}" y1="{bottom}" x2="{width-40}" y2="{bottom}" stroke="#111827"/>',
    ]
    bar_w = 52
    gap = 24
    x = left + 28
    for paper in papers:
        h = 170 * (paper.score / max_score if max_score else 0)
        color = {"arxiv": "#2563eb", "openalex": "#16a34a", "crossref": "#ea580c"}.get(
            paper.candidate.source,
            "#64748b",
        )
        parts.append(f'<rect x="{x}" y="{bottom-h:.1f}" width="{bar_w}" height="{h:.1f}" fill="{color}" opacity="0.88"/>')
        parts.append(f'<text x="{x+6}" y="{bottom+18}" font-family="Arial" font-size="11">#{paper.rank}</text>')
        parts.append(f'<text x="{x-2}" y="{bottom-h-7:.1f}" font-family="Arial" font-size="10">{paper.score:.2f}</text>')
        x += bar_w + gap
    parts.append('<rect x="675" y="78" width="14" height="14" fill="#2563eb"/><text x="696" y="90" font-family="Arial" font-size="12">arXiv</text>')
    parts.append('<rect x="675" y="102" width="14" height="14" fill="#16a34a"/><text x="696" y="114" font-family="Arial" font-size="12">OpenAlex</text>')
    parts.append('<rect x="675" y="126" width="14" height="14" fill="#ea580c"/><text x="696" y="138" font-family="Arial" font-size="12">Crossref</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def write_recent_artifacts(report: RecentReport, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "recent_report.json").write_text(
        _json_dumps(report.to_dict()),
        encoding="utf-8",
    )
    (out_dir / "recent_report.md").write_text(
        render_recent_report(report) + "\n",
        encoding="utf-8",
    )
    (out_dir / "recent_frontier.svg").write_text(
        render_recent_svg(report),
        encoding="utf-8",
    )


def parse_published_date(value: str | None) -> date | None:
    if not value:
        return None
    text = str(value)
    match = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    if match:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    match = re.search(r"(\d{4})-(\d{2})", text)
    if match:
        return date(int(match.group(1)), int(match.group(2)), 1)
    match = re.search(r"(\d{4})", text)
    if match:
        return date(int(match.group(1)), 1, 1)
    return None


def is_query_relevant(candidate: Candidate, query: str) -> bool:
    terms = _query_terms(query)
    if not terms:
        return True
    text = _candidate_text(candidate)
    query_norm = " ".join(terms)
    acronym = "".join(term[0] for term in terms if term)
    if query_norm and query_norm in text:
        return True
    if len(acronym) >= 2 and re.search(rf"\b{re.escape(acronym)}\b", text):
        return True
    matched = sum(1 for term in terms if term in text)
    required = 2 if len(terms) >= 3 else len(terms)
    return matched >= required


def _search_recent_arxiv(
    query: str,
    *,
    per_provider: int,
    since: date,
    until: date,
    client: httpx.Client,
) -> list[Candidate]:
    # Server-side window: newest-first AND bounded to [since, until], so a wide
    # window is a real sweep instead of the ~per_provider newest papers with the
    # rest crowded out before the client-side window filter runs.
    return search_arxiv(
        query,
        max_results=per_provider,
        client=client,
        sort_by="submittedDate",
        since=since.isoformat(),
        before=until.isoformat(),
    )


def _search_recent_openalex(
    query: str,
    *,
    per_provider: int,
    since: date,
    until: date,
    client: httpx.Client,
) -> list[Candidate]:
    return search_openalex(
        query,
        max_results=per_provider,
        client=client,
        since=since.isoformat(),
        before=until.isoformat(),
    )


def _search_recent_crossref(
    query: str,
    *,
    per_provider: int,
    since: date,
    until: date,
    client: httpx.Client,
) -> list[Candidate]:
    return search_crossref(
        query,
        max_results=per_provider,
        client=client,
        since=since.isoformat(),
        before=until.isoformat(),
    )


def _dedupe_key(candidate: Candidate) -> str:
    if arxiv := candidate.arxiv_key():
        return f"arxiv:{arxiv.lower()}"
    if candidate.doi:
        return f"doi:{candidate.doi.lower().removeprefix('https://doi.org/')}"
    if candidate.openalex_id:
        return f"openalex:{candidate.openalex_id.rsplit('/', 1)[-1].lower()}"
    title = re.sub(r"\W+", " ", candidate.title.lower()).strip()
    return f"title:{title}" if title else f"id:{candidate.paper_id}"


def _ids(candidate: Candidate) -> str:
    parts = []
    if arxiv := candidate.arxiv_key():
        parts.append(f"arXiv:{arxiv}")
    if candidate.doi:
        parts.append(f"doi:{candidate.doi}")
    if candidate.openalex_id:
        parts.append(candidate.openalex_id.rsplit("/", 1)[-1])
    return ", ".join(parts) or candidate.paper_id


def _reasons(candidate: Candidate, age_days: int) -> list[str]:
    reasons = [f"{age_days}d old"]
    if candidate.arxiv_key():
        reasons.append("arXiv-linked")
    if candidate.doi:
        reasons.append("DOI")
    if candidate.abstract:
        reasons.append("abstract")
    reasons.append(candidate.source)
    return reasons


def _query_terms(query: str) -> tuple[str, ...]:
    stop = {"and", "or", "the", "for", "with", "using", "into", "from"}
    terms = []
    for term in re.findall(r"[a-z0-9]+", query.lower()):
        if len(term) <= 2 or term in stop:
            continue
        terms.append(term)
    return tuple(dict.fromkeys(terms))


def _candidate_text(candidate: Candidate) -> str:
    return re.sub(
        r"\s+",
        " ",
        f"{candidate.title} {candidate.abstract}".lower(),
    )


def _query_relevance(candidate: Candidate, terms: tuple[str, ...], query: str) -> float:
    if not terms:
        return 1.0
    text = _candidate_text(candidate)
    matched = sum(1 for term in terms if term in text)
    base = matched / len(terms)
    query_norm = " ".join(terms)
    acronym = "".join(term[0] for term in terms if term)
    if query_norm and query_norm in text:
        base += 0.25
    if len(acronym) >= 2 and re.search(rf"\b{re.escape(acronym)}\b", text):
        base += 0.2
    return min(base, 1.0)


def _json_dumps(payload: Any) -> str:
    import json

    return json.dumps(payload, indent=2, sort_keys=True)
