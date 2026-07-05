#!/usr/bin/env python3
"""Fetch paper text from arXiv URLs, DOIs, or Semantic Scholar.

Given a URL like https://arxiv.org/abs/1811.12560 or a bare arXiv ID, this
fetches the paper's title, abstract, authors, and metadata via the arXiv API.
Falls back gracefully — the console must never crash on a bad link.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import httpx

ARXIV_API = "http://export.arxiv.org/api/query"
TIMEOUT = 12.0


def extract_arxiv_id(url_or_id: str) -> str | None:
    """Pull the arXiv ID from various URL formats or a bare ID."""
    url_or_id = url_or_id.strip()
    # https://arxiv.org/abs/1811.12560 or /abs/1811.12560v2
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", url_or_id, re.I)
    if m:
        return m.group(1)
    # https://arxiv.org/abs/cs/0601078
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([a-z\-]+/[0-9]+(?:v\d+)?)", url_or_id, re.I)
    if m:
        return m.group(1)
    # bare ID like 1811.12560 or 2301.04104v1
    m = re.match(r"^([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)$", url_or_id)
    if m:
        return m.group(1)
    return None


def fetch_arxiv(arxiv_id: str) -> dict | None:
    """Fetch paper metadata from the arXiv Atom API. Returns None on failure."""
    try:
        r = httpx.get(
            ARXIV_API,
            params={"id_list": arxiv_id, "max_results": "1"},
            timeout=TIMEOUT,
            follow_redirects=True,
        )
        if r.status_code != 200:
            return None
        return _parse_atom(r.text, arxiv_id)
    except Exception:
        return None


def _parse_atom(xml_text: str, arxiv_id: str) -> dict | None:
    """Parse the Atom XML from arXiv API into a clean dict."""
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    entries = root.findall("atom:entry", ns)
    if not entries:
        return None
    entry = entries[0]

    def txt(tag: str) -> str:
        el = entry.find(f"atom:{tag}", ns)
        return (el.text or "").strip() if el is not None else ""

    title = txt("title").replace("\n", " ").strip()
    abstract = txt("summary").replace("\n", " ").strip()
    published = txt("published")[:10]  # YYYY-MM-DD

    authors = []
    for author_el in entry.findall("atom:author", ns):
        name_el = author_el.find("atom:name", ns)
        if name_el is not None and name_el.text:
            authors.append(name_el.text.strip())

    # categories
    categories = []
    for cat_el in entry.findall("atom:category", ns):
        term = cat_el.get("term", "")
        if term:
            categories.append(term)

    # primary category
    primary_cat_el = entry.find("arxiv:primary_category", ns)
    primary_cat = primary_cat_el.get("term", "") if primary_cat_el is not None else ""

    # DOI if available
    doi_el = entry.find("arxiv:doi", ns)
    doi = doi_el.text.strip() if doi_el is not None and doi_el.text else None

    if not title or title.lower().startswith("error"):
        return None

    return {
        "arxiv_id": arxiv_id,
        "title": title,
        "abstract": abstract,
        "authors": authors[:20],
        "published": published,
        "categories": categories,
        "primary_category": primary_cat,
        "doi": doi,
        "url": f"https://arxiv.org/abs/{arxiv_id}",
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
    }


def fetch_paper(url_or_id: str) -> dict:
    """Main entry: given a URL or arXiv ID, return paper metadata.
    Returns {"error": ...} on failure, otherwise the paper dict with
    an assembled 'text' field suitable for the replication extractor."""
    aid = extract_arxiv_id(url_or_id)
    if not aid:
        return {"error": f"Could not parse an arXiv ID from: {url_or_id}"}
    paper = fetch_arxiv(aid)
    if not paper:
        return {"error": f"arXiv API returned no results for: {aid}"}

    # Assemble a text block for the extraction pipeline
    text_parts = [paper["title"] + "."]
    if paper["authors"]:
        text_parts.append("Authors: " + ", ".join(paper["authors"][:6]) + ".")
    text_parts.append("")
    text_parts.append("Abstract. " + paper["abstract"])
    paper["text"] = "\n".join(text_parts)
    return paper


if __name__ == "__main__":
    import json, sys
    url = sys.argv[1] if len(sys.argv) > 1 else sys.stdin.read().strip()
    result = fetch_paper(url)
    print(json.dumps(result, indent=2))
