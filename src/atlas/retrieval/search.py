"""Scholarly API clients (§4.2, §11, §14.3).

§14.3 hedge: assume server-side date filtering is unreliable — `date_cap()`
always re-filters client-side.
"""

from __future__ import annotations

import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import httpx

# arXiv now 301-redirects http -> https; use https directly and follow redirects.
ARXIV_API = "https://export.arxiv.org/api/query"
S2_API = "https://api.semanticscholar.org/graph/v1"
OPENALEX_API = "https://api.openalex.org"
CROSSREF_API = "https://api.crossref.org"

_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

_OPENALEX_SELECT = (
    "id,doi,title,abstract_inverted_index,publication_date,"
    "ids,primary_location,cited_by_count"
)

# Both APIs throttle under sustained traffic — S2 with 429 (documented), arXiv
# with occasional 503 (observed live, e.g. after ~18 rapid sequential queries).
# Retry with exponential backoff; an S2_API_KEY in the env lifts the S2 ceiling.
_MAX_RETRIES = 4
_BACKOFF_BASE = 1.5


def _new_client(client: httpx.Client | None) -> tuple[httpx.Client, bool]:
    """Return (client, owns_client). Always follows redirects."""
    if client is not None:
        return client, False
    return httpx.Client(timeout=15.0, follow_redirects=True), True


def _s2_headers() -> dict[str, str]:
    key = os.environ.get("S2_API_KEY")
    return {"x-api-key": key} if key else {}


def _openalex_params(params: dict) -> dict:
    """Attach optional OpenAlex auth/mailto without making them required.

    OpenAlex's current docs describe `api_key` as the free-auth path and a tiny
    no-key allowance. Atlas should run in both modes: use OPENALEX_API_KEY when
    present; otherwise rely on the public/no-key allowance for small smoke runs.
    """

    out = dict(params)
    if key := os.environ.get("OPENALEX_API_KEY"):
        out["api_key"] = key
    if mailto := os.environ.get("OPENALEX_MAILTO"):
        out["mailto"] = mailto
    return out


def _get_with_backoff(
    client: httpx.Client, url: str, params: dict, *, headers: dict | None = None
) -> httpx.Response:
    """GET with backoff on 429/503 — both arXiv and S2 throttle under load."""
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        resp = client.get(url, params=params, headers=headers or {})
        if resp.status_code in (429, 503):
            wait = _BACKOFF_BASE ** attempt
            time.sleep(wait)
            last_exc = httpx.HTTPStatusError(
                f"throttled ({resp.status_code})", request=resp.request, response=resp
            )
            continue
        resp.raise_for_status()
        return resp
    if last_exc:
        raise last_exc
    raise RuntimeError("unreachable")


def _s2_get(client: httpx.Client, url: str, params: dict) -> httpx.Response:
    return _get_with_backoff(client, url, params, headers=_s2_headers())


def _arxiv_date_clause(before: str | None = None, since: str | None = None) -> str:
    """arXiv `submittedDate` range clause bounded by an optional `since` (lower)
    and `before` (upper) ISO date (exclusive-ish; the client-side `date_cap`
    hedge enforces exactness). arXiv wants YYYYMMDDHHMM GMT timestamps. Prior-art
    search passes only `before`; recent-paper search passes both to make the
    window server-side instead of crowding it out client-side."""
    lo = re.sub(r"[^0-9]", "", since)[:8].ljust(8, "0") if since else "19000101"
    hi = re.sub(r"[^0-9]", "", before)[:8].ljust(8, "0") if before else "29991231"
    return f"submittedDate:[{lo}0000 TO {hi}0000]"


@dataclass(frozen=True, slots=True)
class Candidate:
    paper_id: str  # arXiv id or S2 paperId
    title: str
    abstract: str
    published: str | None  # ISO date string, for date-capping
    source: str  # "arxiv" | "s2" | "openalex" | "crossref"
    arxiv_id: str | None = None  # S2 externalIds.ArXiv when source="s2"; lets
    # citation-graph (S2-native) candidates be matched back to arXiv ground truth
    doi: str | None = None
    openalex_id: str | None = None
    cited_by_count: int | None = None  # OpenAlex cited_by_count when known; a
    # ranking signal (seminal papers accumulate citations), never an identity key

    def arxiv_key(self) -> str | None:
        """Version-stripped arXiv id from whichever field carries it, or None.
        arXiv-sourced ids live in `paper_id` (bare, versioned); S2-sourced
        candidates carry it in `arxiv_id` only when S2 knew the mapping."""
        raw = self.paper_id if self.source == "arxiv" else self.arxiv_id
        return raw.split("v")[0] if raw else None


def s2_paper_id(candidate: Candidate) -> str:
    """Format a candidate's id for the S2 /paper/{id} endpoint.

    arXiv-sourced ids come off `search_arxiv` bare and versioned
    (`2106.09685v1`); the S2 endpoint needs the external-id form
    `arXiv:2106.09685` (prefixed, version stripped) or it 404s — which would
    make citation expansion silently return nothing. S2-native paperIds pass
    through unchanged."""
    if candidate.source == "arxiv":
        return f"arXiv:{candidate.paper_id.split('v')[0]}"
    return candidate.paper_id


def search_arxiv(
    query: str, max_results: int = 20, client: httpx.Client | None = None,
    *, field: str = "all", sort_by: str | None = None, before: str | None = None,
    since: str | None = None,
) -> list[Candidate]:
    """Keyword search. `field` selects the arXiv search prefix ("all" = default
    full-text; "ti" = title-scoped). `sort_by` (e.g. "submittedDate") overrides
    arXiv's default relevance sort — both used by the Exp B scoped arm.

    `before` (ISO date) pushes a point-in-time cap INTO the query as a
    `submittedDate` range. This matters beyond correctness: without it, a query
    like "NeRF" fills every result slot with post-2020 follow-up papers and the
    original is crowded out before client-side `date_cap` ever runs."""
    client, owns_client = _new_client(client)
    try:
        search_query = f"{field}:{query}"
        if before or since:
            search_query = f"{search_query} AND {_arxiv_date_clause(before, since)}"
        params: dict = {"search_query": search_query, "max_results": max_results}
        if sort_by:
            params["sortBy"] = sort_by
            params["sortOrder"] = "descending"
        resp = _get_with_backoff(client, ARXIV_API, params)
        root = ET.fromstring(resp.text)
        candidates = []
        for entry in root.findall("atom:entry", _ATOM_NS):
            raw_id = entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or ""
            title = (entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").strip()
            summary = (
                entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or ""
            ).strip()
            published = entry.findtext("atom:published", default=None, namespaces=_ATOM_NS)
            candidates.append(
                Candidate(
                    paper_id=raw_id.rsplit("/", 1)[-1],
                    title=title,
                    abstract=summary,
                    published=published,
                    source="arxiv",
                )
            )
        return candidates
    finally:
        if owns_client:
            client.close()


def search_semantic_scholar(
    query: str, max_results: int = 20, client: httpx.Client | None = None,
    *, before: str | None = None, since: str | None = None,
) -> list[Candidate]:
    client, owns_client = _new_client(client)
    try:
        params: dict = {
            "query": query,
            "limit": max_results,
            "fields": "title,abstract,publicationDate,externalIds",
        }
        if before or since:
            # S2 date range "<since>:<before>"; either end may be open. date_cap()
            # re-filters client-side.
            params["publicationDateOrYear"] = f"{since or ''}:{before or ''}"
        resp = _s2_get(client, f"{S2_API}/paper/search", params)
        data = resp.json()
        return [
            Candidate(
                paper_id=item.get("paperId") or "",
                title=item.get("title") or "",
                abstract=item.get("abstract") or "",
                published=item.get("publicationDate"),
                source="s2",
                arxiv_id=(item.get("externalIds") or {}).get("ArXiv"),
                doi=(item.get("externalIds") or {}).get("DOI"),
            )
            for item in data.get("data", [])
        ]
    finally:
        if owns_client:
            client.close()


def search_openalex(
    query: str, max_results: int = 20, client: httpx.Client | None = None,
    *, before: str | None = None, since: str | None = None,
) -> list[Candidate]:
    """OpenAlex work search.

    OpenAlex is Atlas's S2-independent broad scholarly graph provider. We keep
    its records in the same Candidate type so the ranking/review code is
    provider-agnostic. `before`/`since` become server-side
    `to_publication_date`/`from_publication_date` filters (date_cap() still
    re-filters client-side per §14.3).
    """

    client, owns_client = _new_client(client)
    try:
        params = {
            "search": query,
            "per-page": max_results,
            "select": _OPENALEX_SELECT,
        }
        date_filters = []
        if since:
            date_filters.append(f"from_publication_date:{since}")
        if before:
            date_filters.append(f"to_publication_date:{before}")
        if date_filters:
            params["filter"] = ",".join(date_filters)
        resp = _get_with_backoff(
            client,
            f"{OPENALEX_API}/works",
            _openalex_params(params),
        )
        return [_candidate_from_openalex(item) for item in resp.json().get("results", [])]
    finally:
        if owns_client:
            client.close()


def search_crossref(
    query: str, max_results: int = 20, client: httpx.Client | None = None,
    *, before: str | None = None, since: str | None = None,
) -> list[Candidate]:
    """Crossref metadata search. Useful DOI/metadata fallback, not a graph."""

    client, owns_client = _new_client(client)
    try:
        params: dict = {"query": query, "rows": max_results}
        date_filters = []
        if since:
            date_filters.append(f"from-pub-date:{since}")
        if before:
            date_filters.append(f"until-pub-date:{before}")
        if date_filters:
            params["filter"] = ",".join(date_filters)
        resp = _get_with_backoff(
            client,
            f"{CROSSREF_API}/works",
            params,
        )
        items = resp.json().get("message", {}).get("items", [])
        out = []
        for item in items:
            title = " ".join(item.get("title") or []).strip()
            doi = item.get("DOI")
            published = _crossref_date(item)
            out.append(
                Candidate(
                    paper_id=f"doi:{doi}" if doi else item.get("URL", title),
                    title=title,
                    abstract=_strip_jats(item.get("abstract") or ""),
                    published=published,
                    source="crossref",
                    arxiv_id=_arxiv_from_doi(doi),
                    doi=doi,
                )
            )
        return out
    finally:
        if owns_client:
            client.close()


def get_references(paper_id: str, client: httpx.Client | None = None) -> list[Candidate]:
    return _get_citation_edge(paper_id, "references", client)


def get_citations(paper_id: str, client: httpx.Client | None = None) -> list[Candidate]:
    return _get_citation_edge(paper_id, "citations", client)


def get_openalex_work(candidate: Candidate, client: httpx.Client | None = None) -> dict | None:
    """Resolve a Candidate to an OpenAlex work object when possible."""

    client, owns_client = _new_client(client)
    try:
        if candidate.openalex_id:
            work_id = candidate.openalex_id.rsplit("/", 1)[-1]
            resp = _get_with_backoff(
                client,
                f"{OPENALEX_API}/works/{work_id}",
                _openalex_params({}),
            )
            return resp.json()
        if candidate.doi:
            doi = candidate.doi.removeprefix("https://doi.org/")
            resp = _get_with_backoff(
                client,
                f"{OPENALEX_API}/works/doi:{doi}",
                _openalex_params({}),
            )
            return resp.json()
        if arxiv := candidate.arxiv_key():
            # Most arXiv works have DOI 10.48550/arXiv.<id>; OpenAlex accepts
            # DOI singleton lookup for these when indexed.
            resp = _get_with_backoff(
                client,
                f"{OPENALEX_API}/works/doi:10.48550/arXiv.{arxiv}",
                _openalex_params({}),
            )
            return resp.json()
    except Exception:
        return None
    finally:
        if owns_client:
            client.close()
    return None


def get_openalex_references(
    candidate: Candidate, client: httpx.Client | None = None, *, limit: int = 50
) -> list[Candidate]:
    work = get_openalex_work(candidate, client=client)
    if not work:
        return []
    refs = [
        ref.rsplit("/", 1)[-1]
        for ref in work.get("referenced_works", [])[:limit]
        if isinstance(ref, str)
    ]
    return _openalex_bulk_works(refs, client=client)


def get_openalex_citations(
    candidate: Candidate, client: httpx.Client | None = None, *, limit: int = 50
) -> list[Candidate]:
    work = get_openalex_work(candidate, client=client)
    if not work:
        return []
    work_id = str(work.get("id", "")).rsplit("/", 1)[-1]
    if not work_id:
        return []
    client, owns_client = _new_client(client)
    try:
        resp = _get_with_backoff(
            client,
            f"{OPENALEX_API}/works",
            _openalex_params(
                {
                    "filter": f"cites:{work_id}",
                    "per-page": limit,
                    "select": _OPENALEX_SELECT,
                }
            ),
        )
        return [_candidate_from_openalex(item) for item in resp.json().get("results", [])]
    finally:
        if owns_client:
            client.close()


def _get_citation_edge(
    paper_id: str, edge: str, client: httpx.Client | None
) -> list[Candidate]:
    client, owns_client = _new_client(client)
    try:
        resp = _s2_get(
            client,
            f"{S2_API}/paper/{paper_id}/{edge}",
            {"fields": "title,abstract,publicationDate,externalIds"},
        )
        data = resp.json()
        candidates = []
        for item in data.get("data", []):
            node = item.get(edge[:-1]) or {}  # "references" -> "citedPaper" not guaranteed; fallback below
            node = item.get("citedPaper") or item.get("citingPaper") or node
            if not node:
                continue
            candidates.append(
                Candidate(
                    paper_id=node.get("paperId") or "",
                    title=node.get("title") or "",
                    abstract=node.get("abstract") or "",
                    published=node.get("publicationDate"),
                    source="s2",
                    arxiv_id=(node.get("externalIds") or {}).get("ArXiv"),
                )
            )
        return candidates
    finally:
        if owns_client:
            client.close()


def date_cap(candidates: list[Candidate], before: str) -> list[Candidate]:
    """§14.3: client-side post-filter — never trust server-side date filtering alone."""
    return [c for c in candidates if c.published is None or c.published < before]


def _candidate_from_openalex(item: dict) -> Candidate:
    ids = item.get("ids") or {}
    doi = item.get("doi") or ids.get("doi")
    cited = item.get("cited_by_count")
    return Candidate(
        paper_id=str(item.get("id") or ids.get("openalex") or doi or item.get("title") or ""),
        title=item.get("title") or "",
        abstract=_abstract_from_openalex(item.get("abstract_inverted_index") or {}),
        published=item.get("publication_date"),
        source="openalex",
        arxiv_id=_arxiv_from_openalex(item),
        doi=doi.removeprefix("https://doi.org/") if isinstance(doi, str) else doi,
        openalex_id=item.get("id") or ids.get("openalex"),
        cited_by_count=int(cited) if isinstance(cited, (int, float)) else None,
    )


def _openalex_bulk_works(work_ids: list[str], client: httpx.Client | None = None) -> list[Candidate]:
    if not work_ids:
        return []
    client, owns_client = _new_client(client)
    try:
        resp = _get_with_backoff(
            client,
            f"{OPENALEX_API}/works",
            _openalex_params(
                {
                    "filter": "openalex:" + "|".join(work_ids[:100]),
                    "per-page": min(len(work_ids), 100),
                    "select": _OPENALEX_SELECT,
                }
            ),
        )
        return [_candidate_from_openalex(item) for item in resp.json().get("results", [])]
    except Exception:
        # Some OpenAlex filter fields have changed over time; singleton fallback
        # keeps the graph usable if bulk lookup is rejected.
        out: list[Candidate] = []
        for work_id in work_ids[: min(len(work_ids), 25)]:
            try:
                resp = _get_with_backoff(
                    client,
                    f"{OPENALEX_API}/works/{work_id}",
                    _openalex_params({}),
                )
                out.append(_candidate_from_openalex(resp.json()))
            except Exception:
                continue
        return out
    finally:
        if owns_client:
            client.close()


def _abstract_from_openalex(inverted: dict) -> str:
    positions: list[tuple[int, str]] = []
    for word, offsets in inverted.items():
        for offset in offsets or []:
            try:
                positions.append((int(offset), str(word)))
            except (TypeError, ValueError):
                continue
    return " ".join(word for _, word in sorted(positions))


def _arxiv_from_openalex(item: dict) -> str | None:
    ids = item.get("ids") or {}
    for value in [
        ids.get("arxiv"),
        ids.get("arxiv_id"),
        item.get("doi"),
        ids.get("doi"),
        ((item.get("primary_location") or {}).get("landing_page_url")),
    ]:
        found = _arxiv_from_value(value)
        if found:
            return found
    return None


def _arxiv_from_doi(doi: str | None) -> str | None:
    return _arxiv_from_value(doi)


def _arxiv_from_value(value: str | None) -> str | None:
    if not value:
        return None
    text = str(value)
    match = re.search(r"arxiv[.:/](\d{4}\.\d{4,5})(?:v\d+)?", text, re.I)
    return match.group(1) if match else None


def _crossref_date(item: dict) -> str | None:
    for key in ("published-print", "published-online", "published", "created"):
        parts = (item.get(key) or {}).get("date-parts") or []
        if not parts or not parts[0]:
            continue
        year = int(parts[0][0])
        month = int(parts[0][1]) if len(parts[0]) > 1 else 1
        day = int(parts[0][2]) if len(parts[0]) > 2 else 1
        return f"{year:04d}-{month:02d}-{day:02d}"
    return None


def _strip_jats(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text).strip()
