"""Claim extraction + grounding benchmark — the first module of v2's evidence-
based scientific reasoning pipeline (extraction is the step everything
downstream, including Stage-2 support/contradict and Stage-3 evidence lineage,
consumes).

=======================  PRE-REGISTRATION (Law 7)  =======================
Written BEFORE running against the gold set (bench/claims_gold.py, n=12
excerpts / 36 gold claims, first tranche).

Claim MATCH rule (extracted claim recovers a gold claim): token-Jaccard
overlap between normalized token sets >= MATCH_THRESHOLD (0.4). Deterministic
and consistent with the grounding module's own lexical-overlap approach — no
embedding model, since near-verbatim decomposition is the module's own
contract (an extracted claim that requires an embedding to match its gold
claim would itself be evidence extraction has drifted into paraphrase).

Endpoints:
  1. Claim RECALL   = matched gold claims / total gold claims.
  2. Claim PRECISION = extracted claims matching some gold claim / total
     extracted claims. An unmatched extracted claim is either invented
     (hallucination) or a valid decomposition the gold set didn't anticipate —
     the trace distinguishes these on manual read, precision alone conflates
     them, so both are reported.
  3. GROUNDING accuracy | recalled = of claims that matched a gold claim, does
     the assigned span_id's sentence index equal the gold span_idx? Measures
     the deterministic token-Jaccard grounder, not the LLM.
  4. CONTRADICTION-PAIR check (diagnostic, not scored pass/fail at n=2 pairs):
     for each contradicts-pair, are the two excerpts' extracted claim sets
     kept distinct (no claim gets grounded/matched across the pair)? This
     previews the Stage-2 support/contradict module's precondition — claims
     about the same technique must not collapse into one.

Decision rule (directional only, n=12 — same discipline as the n=15 Phase-1
run): recall and precision both >= 0.7 is "extraction is usable as-is, proceed
to Stage 2/3 wiring"; grounding accuracy >= 0.85 is "grounder is usable
as-is"; below either bar is diagnosed via the trace before iterating, not
patched blindly.
=========================================================================

Usage:  PYTHONPATH=src:. python -m bench.claims_bench [out_dir]
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from atlas.claims.extract import extract_claims, ground_claim
from atlas.ingest.spanner import spanify

from bench.claims_gold import GOLD, GoldExample

MATCH_THRESHOLD = 0.4
_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN.findall(text.lower()))


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


@dataclass
class ExcerptResult:
    excerpt_id: str
    extracted: list[str]
    n_gold: int
    n_matched_gold: int          # recall numerator
    n_extracted_matching: int    # precision numerator
    grounding_correct: int       # of matched, span_idx agrees with gold
    grounding_checked: int
    unmatched_extracted: list[str]  # extracted claims matching no gold claim


def evaluate_excerpt(ex: GoldExample, *, model: str | None = None) -> ExcerptResult:
    kwargs = {"model": model} if model else {}
    extracted = extract_claims(ex.text, **kwargs)
    spans = spanify(ex.text, ex.excerpt_id, doc_type="proposal")

    matched_gold_idx: set[int] = set()
    extracted_matches: list[tuple[str, int | None]] = []  # (text, matched gold idx)
    for e in extracted:
        best_idx, best_score = None, 0.0
        for i, g in enumerate(ex.claims):
            score = _jaccard(e, g.text)
            if score > best_score:
                best_idx, best_score = i, score
        if best_score >= MATCH_THRESHOLD:
            matched_gold_idx.add(best_idx)
            extracted_matches.append((e, best_idx))
        else:
            extracted_matches.append((e, None))

    grounding_correct = grounding_checked = 0
    for e, gold_idx in extracted_matches:
        if gold_idx is None:
            continue
        grounding_checked += 1
        m = ground_claim(e, spans)
        if m.span_id is not None and m.span_id.endswith(f":s{ex.claims[gold_idx].span_idx}"):
            grounding_correct += 1

    return ExcerptResult(
        excerpt_id=ex.excerpt_id,
        extracted=extracted,
        n_gold=len(ex.claims),
        n_matched_gold=len(matched_gold_idx),
        n_extracted_matching=sum(1 for _, gi in extracted_matches if gi is not None),
        grounding_correct=grounding_correct,
        grounding_checked=grounding_checked,
        unmatched_extracted=[e for e, gi in extracted_matches if gi is None],
    )


def check_contradiction_pairs(results: dict[str, ExcerptResult]) -> list[dict]:
    out = []
    for ex in GOLD:
        if ex.contradicts is None:
            continue
        a, b = results[ex.excerpt_id], results[ex.contradicts]
        cross = sum(1 for e in a.extracted for f in b.extracted if _jaccard(e, f) >= MATCH_THRESHOLD)
        out.append({"pair": (ex.excerpt_id, ex.contradicts), "cross_matches": cross,
                    "kept_distinct": cross == 0})
    return out


def summarize(results: dict[str, ExcerptResult]) -> dict:
    n_gold = sum(r.n_gold for r in results.values())
    n_matched = sum(r.n_matched_gold for r in results.values())
    n_extracted = sum(len(r.extracted) for r in results.values())
    n_extracted_matching = sum(r.n_extracted_matching for r in results.values())
    n_ground_ok = sum(r.grounding_correct for r in results.values())
    n_ground_checked = sum(r.grounding_checked for r in results.values())
    return {
        "n_excerpts": len(results),
        "recall": round(n_matched / n_gold, 3),
        "precision": round(n_extracted_matching / n_extracted, 3) if n_extracted else None,
        "grounding_accuracy_given_recalled": round(n_ground_ok / n_ground_checked, 3) if n_ground_checked else None,
        "n_gold": n_gold, "n_matched": n_matched,
        "n_extracted": n_extracted, "n_extracted_matching": n_extracted_matching,
        "n_ground_checked": n_ground_checked, "n_ground_ok": n_ground_ok,
        "contradiction_pairs": check_contradiction_pairs(results),
    }


def _print(s: dict, results: dict[str, ExcerptResult]) -> None:
    print(f"=== Claim extraction + grounding (n={s['n_excerpts']} excerpts, {s['n_gold']} gold claims) ===")
    print(f"RECALL    : {s['n_matched']}/{s['n_gold']} = {s['recall']:.2f}  [bar: >=0.70]")
    print(f"PRECISION : {s['n_extracted_matching']}/{s['n_extracted']} = {s['precision']:.2f}  [bar: >=0.70]")
    print(f"GROUNDING | recalled: {s['n_ground_ok']}/{s['n_ground_checked']} = "
          f"{s['grounding_accuracy_given_recalled']:.2f}  [bar: >=0.85]")
    print("\nunmatched (potentially invented) extracted claims:")
    for r in results.values():
        for u in r.unmatched_extracted:
            print(f"  [{r.excerpt_id}] {u}")
    print("\ncontradiction-pair distinctness:")
    for p in s["contradiction_pairs"]:
        print(f"  {p['pair']}: cross_matches={p['cross_matches']} kept_distinct={p['kept_distinct']}")


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("claims_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, ExcerptResult] = {}
    for i, ex in enumerate(GOLD, 1):
        r = evaluate_excerpt(ex)
        results[ex.excerpt_id] = r
        print(f"[{i:2}/{len(GOLD)}] {ex.excerpt_id:28} "
              f"recall={r.n_matched_gold}/{r.n_gold} "
              f"precision_num={r.n_extracted_matching}/{len(r.extracted)}", flush=True)
    summ = summarize(results)
    (out_dir / "claims_rows.json").write_text(
        json.dumps({k: asdict(v) for k, v in results.items()}, indent=2)
    )
    (out_dir / "claims_summary.json").write_text(json.dumps(summ, indent=2))
    print()
    _print(summ, results)
    print(f"\nwrote {out_dir/'claims_summary.json'}")


if __name__ == "__main__":
    main()
