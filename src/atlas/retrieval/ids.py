"""Cross-provider paper identity (arXiv ↔ DOI ↔ OpenAlex ↔ S2).

The Stage-1 benchmark showed a "right paper, wrong id" failure class: the
correct prior-art paper enters the pool as an S2/OpenAlex record with no arXiv
mapping, so strict arXiv-id scoring counts a miss even though retrieval
succeeded. This module gives every candidate a *canonical identity key* and an
`IdentityIndex` that merges records which share any identifier, so pooling,
in-degree accounting, and benchmark scoring all agree on what "same paper"
means regardless of which provider surfaced it.

Identity priority: arXiv id > DOI > OpenAlex id > provider paper_id. The
arXiv DOI form `10.48550/arXiv.<id>` is folded back into the arXiv id so the
same paper never splits across the two.
"""

from __future__ import annotations

import re

from atlas.retrieval.search import Candidate

_ARXIV_NEW = re.compile(r"(\d{4}\.\d{4,5})(?:v\d+)?$")
_ARXIV_OLD = re.compile(r"([a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$", re.I)
_ARXIV_DOI = re.compile(r"^10\.48550/arxiv\.(.+)$", re.I)


def normalize_arxiv(raw: str | None) -> str | None:
    """Version-stripped, lowercased arXiv id from a bare id, URL, or DOI form."""
    if not raw:
        return None
    text = str(raw).strip()
    text = re.sub(r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/", "", text, flags=re.I)
    text = re.sub(r"^arxiv:", "", text, flags=re.I)
    if doi_match := _ARXIV_DOI.match(text):
        text = doi_match.group(1)
    for pattern in (_ARXIV_NEW, _ARXIV_OLD):
        if match := pattern.search(text):
            return match.group(1).lower()
    return None


def normalize_doi(raw: str | None) -> str | None:
    """Lowercased bare DOI (prefix/URL stripped), or None."""
    if not raw:
        return None
    text = str(raw).strip().lower()
    text = text.removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    text = text.removeprefix("doi:")
    return text if text.startswith("10.") else None


def normalize_openalex(raw: str | None) -> str | None:
    """Bare uppercase OpenAlex work id (`W...`), or None."""
    if not raw:
        return None
    tail = str(raw).strip().rsplit("/", 1)[-1].upper()
    return tail if re.fullmatch(r"W\d+", tail) else None


def normalize_title(title: str | None) -> str | None:
    """Aggressively normalized title, usable as a weak last-resort identity."""
    if not title:
        return None
    text = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    return text or None


def candidate_ids(candidate: Candidate) -> set[str]:
    """Every namespaced identifier this candidate is known under."""
    ids: set[str] = set()
    if arxiv := normalize_arxiv(
        candidate.paper_id if candidate.source == "arxiv" else candidate.arxiv_id
    ):
        ids.add(f"arxiv:{arxiv}")
    # A DOI can itself encode an arXiv id; normalize_arxiv folds it back.
    if candidate.doi:
        if arxiv_from_doi := normalize_arxiv(candidate.doi):
            ids.add(f"arxiv:{arxiv_from_doi}")
        elif doi := normalize_doi(candidate.doi):
            ids.add(f"doi:{doi}")
    if openalex := normalize_openalex(candidate.openalex_id):
        ids.add(f"openalex:{openalex}")
    if candidate.paper_id and candidate.source not in ("arxiv",):
        if arxiv_from_pid := normalize_arxiv(candidate.paper_id):
            ids.add(f"arxiv:{arxiv_from_pid}")
        elif doi_from_pid := normalize_doi(candidate.paper_id.removeprefix("doi:")):
            ids.add(f"doi:{doi_from_pid}")
        else:
            ids.add(f"{candidate.source}:{candidate.paper_id}")
    return ids


def canonical_key(candidate: Candidate) -> str:
    """Single stable identity key: arXiv > DOI > OpenAlex > provider id > title."""
    ids = candidate_ids(candidate)
    for namespace in ("arxiv:", "doi:", "openalex:"):
        for identifier in sorted(ids):
            if identifier.startswith(namespace):
                return identifier
    if ids:
        return sorted(ids)[0]
    if title := normalize_title(candidate.title):
        return f"title:{title}"
    return f"anon:{id(candidate)}"


_NAMESPACE_PRIORITY = {"arxiv": 0, "doi": 1, "openalex": 2}


def _key_rank(key: str) -> tuple[int, str]:
    namespace = key.split(":", 1)[0]
    return (_NAMESPACE_PRIORITY.get(namespace, 9), key)


class IdentityIndex:
    """Union-find over namespaced identifiers.

    Feeding candidates in merges every record that shares ANY identifier, so a
    paper first seen as an OpenAlex work and later as an arXiv record resolves
    to one key. Each merged group's representative is its strongest-namespace
    member (arXiv > DOI > OpenAlex > provider id).
    """

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._best: dict[str, str] = {}  # root -> strongest key in its group

    def _find(self, key: str) -> str:
        if key not in self._parent:
            self._parent[key] = key
            self._best[key] = key
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[key] != root:  # path compression
            self._parent[key], key = root, self._parent[key]
        return root

    def _union(self, a: str, b: str) -> None:
        ra, rb = self._find(a), self._find(b)
        if ra == rb:
            return
        self._parent[rb] = ra
        self._best[ra] = min(self._best[ra], self._best.pop(rb), key=_key_rank)

    def add(self, candidate: Candidate) -> str:
        """Register the candidate's identifiers; returns its canonical key."""
        ids = sorted(candidate_ids(candidate))
        if not ids:
            return canonical_key(candidate)
        for other in ids[1:]:
            self._union(ids[0], other)
        return self._best[self._find(ids[0])]

    def resolve(self, candidate: Candidate) -> str:
        """Canonical key for a candidate, honoring merges seen so far."""
        ids = sorted(candidate_ids(candidate))
        known = [i for i in ids if i in self._parent]
        if not known:
            return canonical_key(candidate)
        return min(
            (self._best[self._find(i)] for i in known), key=_key_rank
        )

    def same(self, a: Candidate, b: Candidate) -> bool:
        self.add(a)
        self.add(b)
        return self.resolve(a) == self.resolve(b)
