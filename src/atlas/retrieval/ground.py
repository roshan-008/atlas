"""Retrieval-grounded canonicalization (the invented-name rescue path).

The Stage-2 2x2 benchmark isolated the single worst retrieval failure mode:
for coined/recent concepts the model *invents* terminology ("Input-Dependent
Linear Recurrent Layer" instead of "Mamba"), every fired query is a paraphrase,
and keyword search returns junk — the real prior art never enters the pool.

`build_ladder_multipass` already feeds returned titles back to the model as
recall cues, but it fails exactly when needed most: if pass-1 queries are junk,
the cues are junk too, and the model is being asked to spot a name inside
noise. This module hardens the loop with two deterministic steps between the
passes:

1. **Cue relevance filtering** — titles are kept as cues only when they share
   enough content vocabulary with the atom, so off-domain noise (quantum
   decoders for a "majority voting" query) never reaches the model.
2. **Statistical name mining** — candidate method names are extracted from the
   surviving titles *without* the LLM: coined names concentrate in title
   patterns ("Mamba: Linear-Time Sequence Modeling…") and in n-grams repeated
   across independent relevant titles. Mined names are both fed to the model
   as explicit candidates and appended to the ladder directly, so retrieval
   gets the name even when the model still fails to adopt it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from atlas.agents.llm import DEFAULT_MODEL
from atlas.retrieval import taxonomy
from atlas.retrieval.ladder import (
    ConceptLadder,
    all_queries,
    build_ladder,
    ground_ladder,
    merge_ladders,
)

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")

# Pure function words: an n-gram that starts or ends with one of these is a
# phrase fragment, never a method name.
_FUNCTION_WORDS = frozenset(
    """a an and are as at be by for from in into is it its of on or over than
    that the their this those to toward towards under using via with without
    we our""".split()
)

# Vocabulary so generic in ML paper titles that it carries no naming signal on
# its own. Names may *end* with these ("state space model", "graph neural
# network") but an n-gram made ONLY of these ("deep learning model") is noise.
_GENERIC = _FUNCTION_WORDS | frozenset(
    """new novel improved improving efficient effective robust general
    generalized deep learning neural network networks model models modeling
    method methods approach approaches framework frameworks task tasks
    based aware study survey review analysis empirical evaluation
    benchmark benchmarks large language data training inference""".split()
)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text)


def _stem(token: str) -> str:
    """Crude plural fold so "state spaces" and "state space" count together.
    Not linguistics — just a consistent normalization for matching."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _content_tokens(text: str) -> set[str]:
    """Stemmed, hyphen-split content vocabulary for relevance overlap.
    Hyphen splitting matters: an atom says "state-transition" and
    "linear-time" while titles say "state" and "linear" — without the split
    the overlap silently reads as zero."""
    out: set[str] = set()
    for token in _tokens(text):
        for part in token.lower().split("-"):
            part = _stem(part)
            if len(part) > 2 and part not in _GENERIC:
                out.add(part)
    return out


def relevant_titles(
    titles: list[str], atom_text: str, *, min_overlap: int = 2, max_titles: int = 24
) -> list[str]:
    """Keep titles that share at least `min_overlap` content tokens with the
    atom, best-first. This is the anti-poisoning gate for cue feedback."""
    atom_vocab = _content_tokens(atom_text)
    scored: list[tuple[int, str]] = []
    seen: set[str] = set()
    for title in titles:
        cleaned = title.strip()
        lower = cleaned.lower()
        if not cleaned or lower in seen:
            continue
        seen.add(lower)
        overlap = len(_content_tokens(cleaned) & atom_vocab)
        if overlap >= min_overlap:
            scored.append((overlap, cleaned))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [title for _, title in scored[:max_titles]]


def _colon_prefix_names(title: str) -> list[str]:
    """Coined method names concentrate in the "<Name>: <description>" title
    pattern. A short prefix (<= 4 tokens, not all stopwords) is a strong
    candidate for the field's actual name of the technique."""
    if ":" not in title:
        return []
    prefix = title.split(":", 1)[0].strip()
    toks = _tokens(prefix)
    if not 1 <= len(toks) <= 4:
        return []
    if all(t.lower() in _GENERIC for t in toks):
        return []
    return [prefix]


def mine_names(
    titles: list[str], atom_text: str, *, top_k: int = 8, min_titles: int = 2
) -> list[str]:
    """Mine candidate canonical names from retrieved titles, no LLM involved.

    Colon-prefix names count once per distinct title; n-grams (2–4 tokens) must
    recur across `min_titles` distinct titles. Both are scored by distinct-title
    frequency — a name the literature actually uses shows up independently."""
    kept = relevant_titles(titles, atom_text)
    if not kept:
        return []
    prefix_counts: Counter[str] = Counter()
    ngram_counts: Counter[str] = Counter()
    for title in kept:
        for name in _colon_prefix_names(title):
            prefix_counts[name.lower()] += 1
        toks = [_stem(t.lower()) for t in _tokens(title)]
        seen_in_title: set[str] = set()
        for size in (2, 3, 4):
            for start in range(len(toks) - size + 1):
                window = toks[start : start + size]
                # A name-shaped n-gram neither starts nor ends with a function
                # word, and contains at least one non-generic content token
                # ("state space model" passes; "deep learning model" does not).
                if window[0] in _FUNCTION_WORDS or window[-1] in _FUNCTION_WORDS:
                    continue
                if not any(t not in _GENERIC for t in window):
                    continue
                gram = " ".join(window)
                if gram not in seen_in_title:
                    seen_in_title.add(gram)
                    ngram_counts[gram] += 1

    scored: list[tuple[float, str]] = []
    for name, count in prefix_counts.items():
        scored.append((count + 1.5, name))  # colon prefixes outrank plain n-grams
    for gram, count in ngram_counts.items():
        if count >= min_titles:
            scored.append((float(count), gram))
    # Equal-count nested phrases: keep the LONGEST ("state space model" must
    # beat its own fragments "state space" / "space model" to the dedup gate).
    scored.sort(key=lambda pair: (-pair[0], -len(pair[1].split()), pair[1]))

    out: list[str] = []
    for _, name in scored:
        if any(name in existing or existing in name for existing in out):
            continue  # keep the highest-scored variant of nested phrases
        out.append(name)
        if len(out) >= top_k:
            break
    return out


@dataclass(frozen=True, slots=True)
class GroundedLadder:
    ladder: ConceptLadder
    mined_names: list[str] = field(default_factory=list)
    cue_titles: list[str] = field(default_factory=list)
    n_cue_queries: int = 0


def grounded_ladder(
    atom_text: str,
    search_titles: Callable[[str], list[str]],
    *,
    model: str = DEFAULT_MODEL,
    cue_queries: int = 8,
    max_cues: int = 12,
    ground: bool = True,
) -> GroundedLadder:
    """Two-pass canonicalization with relevance-filtered, statistically mined cues.

    Pass 1 canonicalizes cold. Every facet's queries (not just the canonical
    guesses — parent/adjacent facets often retrieve the on-topic titles when
    the canonical guess is invented) feed a title sweep; surviving titles are
    mined for names; pass 2 re-canonicalizes with mined names + titles as
    hints. Mined names are also appended to the ladder directly so retrieval
    fires them even if the model ignores the hint."""
    first = build_ladder(atom_text, model=model)
    queries = all_queries(first)[:cue_queries]
    raw_titles: list[str] = []
    for query in queries:
        try:
            raw_titles.extend(search_titles(query))
        except Exception:  # noqa: BLE001, S112 — cue sweep is best-effort
            continue
    cues = relevant_titles(raw_titles, atom_text, max_titles=max_cues)
    mined = mine_names(raw_titles, atom_text)

    if not cues and not mined:
        final = ground_ladder(first) if ground else first
        return GroundedLadder(ladder=final, n_cue_queries=len(queries))

    hints = [f"candidate name: {name}" for name in mined] + cues
    try:
        second = build_ladder(atom_text, model=model, hints=hints[: max_cues + 8])
        merged = merge_ladders(first, second)
    except Exception:  # noqa: BLE001 — pass 2 is an upgrade, not a dependency
        merged = first

    # Deterministic injection: mined names become queries regardless of whether
    # the model adopted them. Taxonomy-known names are canonical-grade.
    known = [name for name in mined if taxonomy.is_known(name)]
    unknown = [name for name in mined if not taxonomy.is_known(name)]
    merged = merge_ladders(
        merged,
        ConceptLadder(canonical_names=known, child_concepts=unknown),
    )
    final = ground_ladder(merged) if ground else merged
    return GroundedLadder(
        ladder=final,
        mined_names=mined,
        cue_titles=cues,
        n_cue_queries=len(queries),
    )
