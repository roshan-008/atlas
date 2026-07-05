"""Concept ladder + canonicalization (§4.1).

Prior-art retrieval fails when a proposal paraphrases a known technique into
non-canonical vocabulary (e.g. describing "mixture of experts" as "token
routing"): keyword search then surfaces look-alikes instead of the actual prior
art (Switch Transformer, GShard, Sparsely-Gated MoE). So the ladder's first job
is *concept canonicalization* — mapping the proposal's private wording onto the
accepted names, aliases, historical terms, and neighbouring families a field
actually uses — and only then expanding to search queries.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, field_validator

from atlas.agents.llm import DEFAULT_MODEL, complete_structured, complete_text
from atlas.retrieval import taxonomy

_SYSTEM_PROMPT = (
    "You are a concept-canonicalization engine for a prior-art search system. "
    "Research proposals routinely paraphrase or rename a well-known technique to "
    "sound novel; your job is to recover the vocabulary the relevant research "
    "COMMUNITIES actually use, so keyword search can find the real prior art.\n"
    "Given a research atom, emit these facets (each a flat list of plain search "
    "strings):\n"
    "- canonical_names: the accepted name(s) of the technique the atom describes. "
    "If the atom paraphrases a named method, NAME IT — do not merely re-describe "
    "the mechanism (a description of routing tokens to a subset of expert "
    "subnetworks IS 'mixture of experts'/'MoE'; fetching documents at inference "
    "to condition generation IS 'retrieval-augmented generation'/'RAG').\n"
    "- aliases: cross-community / alternate names for the same idea.\n"
    "- historical_names: older or superseded terminology for it.\n"
    "- parent_concepts: broader families it belongs to.\n"
    "- child_concepts: specific named variants, methods, or systems (e.g. "
    "'Switch Transformer', 'GShard', 'BASE Layers').\n"
    "- adjacent_concepts: neighbouring but distinct techniques worth checking.\n"
    "- competing_terminology: rival terms different subfields use for the idea.\n"
    "Bias toward RECALL — a wrong term costs one wasted query, a missed canonical "
    "name costs the whole search. Every list entry MUST be a plain string, never "
    "an object."
)


def _coerce_terms(value: Any) -> list[str]:
    """Small local models frequently return concept lists in malformed shapes —
    a list of ``{"term": "..."}`` dicts, a dict keyed by concept name, or a bare
    string. Because a ladder parse failure silently degrades Stage 2 to a
    raw-proposal query (which returns irrelevant junk), we normalize whatever the
    model emits into a flat list of query strings instead of rejecting it."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.keys())  # {concept: desc, ...} -> concept names
    out: list[str] = []
    for item in value if isinstance(value, list) else [value]:
        if isinstance(item, str):
            s = item.strip()
        elif isinstance(item, dict):
            # explicit name field first; else the KEY (observed {concept: desc}
            # shape); else any string value.
            picked = (item.get("term") or item.get("name") or item.get("concept")
                      or next((k for k in item if isinstance(k, str) and k.strip()), None)
                      or next((v for v in item.values() if isinstance(v, str)), None))
            s = str(picked).strip() if picked is not None else ""
        else:
            s = str(item).strip()
        if s:
            out.append(s)
    return out


class ConceptLadder(BaseModel):
    """Canonicalized concept facets for a proposal atom. All facets default to
    empty so a small model that omits one still yields a usable ladder."""

    canonical_names: list[str] = []
    aliases: list[str] = []
    historical_names: list[str] = []
    parent_concepts: list[str] = []
    child_concepts: list[str] = []
    adjacent_concepts: list[str] = []
    competing_terminology: list[str] = []

    @field_validator(
        "canonical_names", "aliases", "historical_names", "parent_concepts",
        "child_concepts", "adjacent_concepts", "competing_terminology",
        mode="before",
    )
    @classmethod
    def _normalize(cls, v: Any) -> list[str]:
        return _coerce_terms(v)


# Query priority: most precise / canonical first, neighbours last (they are the
# noisiest — the reviewer's entailment check, not retrieval, enforces precision).
_QUERY_ORDER = (
    "canonical_names",
    "aliases",
    "historical_names",
    "competing_terminology",
    "child_concepts",
    "parent_concepts",
    "adjacent_concepts",
)


def build_ladder(
    atom_text: str, *, model: str = DEFAULT_MODEL, hints: list[str] | None = None
) -> ConceptLadder:
    """Canonicalize an atom into concept facets. When `hints` (e.g. titles of papers
    a first-pass keyword search returned) are supplied, they are shown to the model
    as recall cues — this is how retrieval feedback rescues a name the model could not
    produce cold (it recognizes "Mamba" in a returned title even if it invented
    "Input-Dependent Linear Recurrent Layer" on pass 1)."""
    hint_block = ""
    if hints:
        joined = "\n".join(f"- {h}" for h in hints[:12])
        hint_block = (
            "\nA keyword search for related work returned these paper TITLES. Use them "
            "as cues: if any names the established technique the atom describes, adopt "
            "that name as a canonical_name.\n"
            f"{joined}\n"
        )
    prompt = (
        "Canonicalize and expand this research atom for prior-art search.\n"
        f"ATOM: {atom_text}\n"
        f"{hint_block}\n"
        'Respond with JSON containing these keys, each a list of plain strings: '
        '{"canonical_names": [...], "aliases": [...], "historical_names": [...], '
        '"parent_concepts": [...], "child_concepts": [...], '
        '"adjacent_concepts": [...], "competing_terminology": [...]}'
    )
    return complete_structured(prompt, ConceptLadder, model=model, system=_SYSTEM_PROMPT)


_HYDE_SYSTEM = (
    "You write a single realistic paper abstract for the method a research atom "
    "describes, as if you were the authors introducing it. Use the field's "
    "standard descriptive vocabulary densely and concretely."
)


def hypothetical_abstract(atom_text: str, *, model: str = DEFAULT_MODEL) -> str:
    """Generate a hypothetical abstract for the atom (HyDE).

    Routes around opaque-name recall: a model that cannot recall the coined name
    "Mamba" can usually still reproduce the *descriptive* language around it
    ("selective state spaces", "linear-time", "hardware-aware") because that
    vocabulary is far more frequent in training data than the coined term. We
    then canonicalize from that richer text instead of the terse proposal."""
    prompt = (
        "Write ONE paragraph: the abstract of the paper that introduced the "
        "technique described below. Name concrete mechanisms and use the "
        "terminology the relevant subfield actually uses. Do not hedge.\n\n"
        f"TECHNIQUE: {atom_text}"
    )
    return complete_text(prompt, model=model, system=_HYDE_SYSTEM)


def build_ladder_hyde(
    atom_text: str, *, model: str = DEFAULT_MODEL, ground: bool = True
) -> ConceptLadder:
    """HyDE canonicalization: expand the atom into a hypothetical abstract, then
    canonicalize from that abstract rather than the terse proposal. Falls back to
    a cold ladder on the original atom if abstract generation fails."""
    try:
        abstract = hypothetical_abstract(atom_text, model=model)
    except Exception:  # noqa: BLE001 — degrade to cold canonicalization
        abstract = ""
    source = f"{atom_text}\n\nRelated abstract:\n{abstract}" if abstract.strip() else atom_text
    ladder = build_ladder(source, model=model)
    return ground_ladder(ladder) if ground else ladder


def merge_ladders(a: ConceptLadder, b: ConceptLadder) -> ConceptLadder:
    """Union two ladders facet-by-facet, preserving order and de-duplicating."""
    merged: dict[str, list[str]] = {}
    for facet in _QUERY_ORDER:
        merged[facet] = list(dict.fromkeys(getattr(a, facet) + getattr(b, facet)))
    return ConceptLadder(**merged)


def ground_ladder(ladder: ConceptLadder) -> ConceptLadder:
    """Snap every facet's terms onto known taxonomy names where a close variant
    exists (§4.1 grounding), so the ladder queries accepted vocabulary instead of the
    model's private wording. Cannot invent a name from nothing — only recovers near
    variants — but it removes the easy canonicalization misses for free."""
    grounded: dict[str, list[str]] = {
        facet: taxonomy.ground(getattr(ladder, facet)) for facet in _QUERY_ORDER
    }
    return ConceptLadder(**grounded)


def build_ladder_multipass(
    atom_text: str,
    search_titles: Callable[[str], list[str]],
    *,
    model: str = DEFAULT_MODEL,
    per_query: int = 3,
    ground: bool = True,
) -> ConceptLadder:
    """Two-pass canonicalization with retrieval feedback.

    Pass 1 canonicalizes cold; we then search the top canonical/alias queries, feed
    the returned paper titles back as recall cues, and canonicalize again. The two
    ladders are merged and (optionally) grounded against the taxonomy. This targets
    the benchmark's bimodal-recognition failure: query re-ranking cannot recover an
    absent name, but a returned title often contains it."""
    first = build_ladder(atom_text, model=model)
    cues: list[str] = []
    seen: set[str] = set()
    for q in all_queries(first)[:per_query]:
        try:
            for title in search_titles(q):
                t = title.strip()
                if t and t.lower() not in seen:
                    seen.add(t.lower())
                    cues.append(t)
        except Exception:  # noqa: BLE001, S112 — feedback is best-effort
            continue
    if not cues:
        return ground_ladder(first) if ground else first
    second = build_ladder(atom_text, model=model, hints=cues)
    merged = merge_ladders(first, second)
    return ground_ladder(merged) if ground else merged


def all_queries(ladder: ConceptLadder) -> list[str]:
    """Flatten the facets into an ordered, de-duplicated query list — canonical
    names first (most precise), adjacent concepts last (noisiest)."""
    ordered: list[str] = []
    for facet in _QUERY_ORDER:
        ordered += getattr(ladder, facet)
    return list(dict.fromkeys(q for q in ordered if q.strip()))
