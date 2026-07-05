"""Offline rescore for Stage-1 retention artifacts.

`bench.stage1_filter` now persists the full ranked pool (`pool`: key/title/
in_degree) so ranker changes can be tested without reissuing arXiv/S2 calls.
This rescorer is intentionally conservative: older artifacts do not preserve
abstracts, publication dates, or seed identity, so it reconstructs title-only
Candidates and infers an arXiv publication year only when possible.

Usage:
  PYTHONPATH=src:. python -m bench.stage1_rescore \
    bench/results/stage1_rerun/stage1_rows.json \
    bench/results/stage1_rerun_v2_rescore --embed lexical
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from atlas.retrieval.rank import rank_candidates
from atlas.retrieval.search import Candidate
from bench.stage1_filter import CUTOFFS, RETENTION_BAR, PoolResult, summarize
from bench.stage2 import GROUND_TRUTH, Concept


_ARXIV_RE = re.compile(r"^(\d{2})(\d{2})\.\d+")
_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def lexical_embed(texts: list[str]) -> np.ndarray:
    """Tiny deterministic bag-of-words embedding for artifact triage.

    It avoids importing sentence-transformers when the saved artifact only has
    titles anyway. This is not a substitute for the true live SPECTER+abstract
    sweep; it is a fast way to see whether preserved rows already clear the bar.
    """
    vocab = sorted({token for text in texts for token in _tokens(text)})
    if not vocab:
        return np.zeros((len(texts), 0))
    index = {token: i for i, token in enumerate(vocab)}
    vectors = np.zeros((len(texts), len(vocab)), dtype=float)
    for row, text in enumerate(texts):
        for token in _tokens(text):
            vectors[row, index[token]] = 1.0
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def _published_from_key(key: str) -> str | None:
    match = _ARXIV_RE.match(key)
    if not match:
        return None
    yy, mm = int(match.group(1)), int(match.group(2))
    year = 2000 + yy if yy < 90 else 1900 + yy
    if not 1 <= mm <= 12:
        return None
    return f"{year:04d}-{mm:02d}-01"


def _candidate(row: dict) -> Candidate:
    key = str(row["key"])
    arxiv_like = _ARXIV_RE.match(key) is not None
    return Candidate(
        paper_id=key,
        title=str(row.get("title") or key),
        abstract="",
        published=_published_from_key(key),
        source="arxiv" if arxiv_like else "s2",
        arxiv_id=key if arxiv_like else None,
    )


@dataclass
class RescoreRow:
    idea_id: str
    pool_size: int
    has_strict_target: bool
    has_any_target: bool
    strict_rank: int | None
    any_rank: int | None


def _find_rank(ranked_keys: list[str], ids: tuple[str, ...]) -> int | None:
    idset = set(ids)
    for index, key in enumerate(ranked_keys, 1):
        if key in idset:
            return index
    return None


def rescore_row(
    row: dict,
    concept: Concept,
    *,
    embed: Callable[[list[str]], np.ndarray],
) -> RescoreRow:
    pool_rows = row.get("pool") or []
    candidates = [_candidate(item) for item in pool_rows]
    in_degree = {
        str(item["key"]): int(item.get("in_degree") or 0)
        for item in pool_rows
        if item.get("key")
    }
    ranked = rank_candidates(concept.atom_text, candidates, in_degree, embed=embed)
    keys = [item.candidate.arxiv_key() or item.candidate.paper_id for item in ranked]
    strict_rank = _find_rank(keys, concept.key_arxiv_ids)
    any_rank = _find_rank(keys, concept.prior_art_ids)
    return RescoreRow(
        idea_id=concept.idea_id,
        pool_size=len(candidates),
        has_strict_target=strict_rank is not None,
        has_any_target=any_rank is not None,
        strict_rank=strict_rank,
        any_rank=any_rank,
    )


def _bar_status(summary: dict) -> dict:
    strict_at_20 = summary["retention_strict"].get(20)
    any_at_20 = summary["retention_any"].get(20)
    return {
        "pre_registered_bar": f"strict >= {RETENTION_BAR} at N <= 20",
        "strict_at_20": strict_at_20,
        "any_at_20": any_at_20,
        "bar_cleared": strict_at_20 is not None and strict_at_20 >= RETENTION_BAR,
    }


def main() -> None:
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    in_path = Path(args[0])
    out_dir = Path(args[1]) if len(args) > 1 else in_path.with_suffix("").with_name(
        in_path.stem + "_rescore"
    )
    embed_name = "lexical"
    if "--embed" in args:
        embed_name = args[args.index("--embed") + 1]
    if embed_name == "lexical":
        embed = lexical_embed
    elif embed_name == "specter":
        from atlas.retrieval.embed import embed_texts

        embed = embed_texts
    else:
        raise SystemExit("--embed must be 'lexical' or 'specter'")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = json.loads(in_path.read_text(encoding="utf-8"))
    concepts = {concept.idea_id: concept for concept in GROUND_TRUTH}

    rescored: list[RescoreRow] = []
    for row in raw_rows:
        concept = concepts.get(row.get("idea_id"))
        if concept is None:
            continue
        out = rescore_row(row, concept, embed=embed)
        rescored.append(out)
        print(
            f"{out.idea_id:24} pool={out.pool_size:3} "
            f"strict_rank={out.strict_rank} any_rank={out.any_rank}",
            flush=True,
        )

    pool_results = [PoolResult(**asdict(row)) for row in rescored]
    summary = summarize(pool_results)
    summary["rescore_note"] = (
        f"offline title-only rescore of preserved pool rows using {embed_name!r} "
        "embedding; abstracts and exact publication dates were not present in the artifact"
    )
    summary["embed"] = embed_name
    summary["bar"] = _bar_status(summary)
    (out_dir / "stage1_rescore_rows.json").write_text(
        json.dumps([asdict(row) for row in rescored], indent=2),
        encoding="utf-8",
    )
    (out_dir / "stage1_rescore_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print()
    print(f"strict@20={summary['bar']['strict_at_20']} any@20={summary['bar']['any_at_20']}")
    print("BAR CLEARED" if summary["bar"]["bar_cleared"] else "BAR NOT CLEARED")
    print(f"wrote {out_dir/'stage1_rescore_summary.json'}")


if __name__ == "__main__":
    main()
