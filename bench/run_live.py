"""Live tier: real arXiv + Semantic Scholar + Ollama reviewer.

Retrieval is CAPPED for tractability (each live mission is minutes otherwise),
but the parts that determine *correctness* are the REAL Stage-2 machinery:
  - single-atom Stage-1 stand-in (real decompose validated separately; it is
    ~60s/call and dominates wall-clock, so accuracy runs use one atom)
  - REAL concept ladder (Stage 2 brain, Ollama) generates the search queries —
    this is what makes retrieval relevant; a raw-proposal query returns junk.
    SPECTER embedding + HDBSCAN clustering are bypassed; candidates are capped
    to `MAX_CANDS` unique papers drilled from the top ladder queries.
  - each retrieved paper is chunked (title+abstract, `CHUNK_SENTS`-sentence
    chunks, `MAX_CHUNKS`/paper) into rich evidence spans — NOT sentence-1, which
    starves the reviewer of the context needed to detect entailment.
  - real, stance-blind Ollama reviewer (Stage 3) over every atom-span pair
  - real evidence gate + report (Stage 4)

Usage: python -m bench.run_live [out_dir]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import re
from bench.harness import RunOutcome, rollup
from bench.live_ideas import live_ideas
from bench.metrics import format_report, summarise
from atlas.agents.proposer import decompose
from atlas.agents.reviewer import review_checklist
from atlas.agents.researcher import ResearchResult
from atlas.kernel.event_store import EventStore
from atlas.kernel.fact_store import FactStore
from atlas.kernel.objects import Claim, Location, SourceSpan
from atlas.kernel.store import Store
from atlas.orchestrator import run_propose
from atlas.retrieval.loop import LoopResult
from atlas.retrieval.ladder import all_queries, build_ladder
from atlas.retrieval.search import search_arxiv, search_semantic_scholar
import httpx
import uuid as _uuid
from atlas.kernel.objects import ClaimStatus
from atlas.kernel.provenance import make_provenance

MAX_CANDS = 20     # sweep-determined: title recall 0.50@4 -> 0.75@20, plateau at 20
ARXIV_RETRIES = 2
CHUNK_SENTS = 3     # sentences per evidence chunk fed to the reviewer
MAX_CHUNKS = 2      # chunks per paper (bounds reviewer fan-out)

_SENT = re.compile(r"(?<=[.!?])\s+")


def chunk_spans(title: str, abstract: str, doc_id: str) -> list[SourceSpan]:
    """Build rich multi-sentence evidence spans from a retrieved paper.

    Feeding the reviewer a single truncated sentence starves it of the context
    needed to detect entailment (the claim of a paper is rarely in sentence 1),
    which manufactures false 'NO_PRIOR_ART'. Instead we chunk the paper's own
    summary (title + abstract) into a few coherent multi-sentence spans so the
    stance-blind reviewer sees what the paper actually claims. These spans live
    only in the per-mission temp store and are discarded after Stage 4."""
    text = f"{title.strip()}. {abstract.strip()}".strip()
    sents = [s.strip() for s in _SENT.split(text) if s.strip()]
    spans: list[SourceSpan] = []
    cursor = 0
    for i in range(0, len(sents), CHUNK_SENTS):
        if len(spans) >= MAX_CHUNKS:
            break
        chunk = " ".join(sents[i : i + CHUNK_SENTS])
        start = text.find(chunk, cursor)
        if start < 0:
            start = cursor
        end = start + len(chunk)
        cursor = end
        spans.append(SourceSpan.create(
            span_id=f"{doc_id}:chunk{len(spans)}",
            doc_id=doc_id,
            location=Location(section=None, paragraph=0, sentence=len(spans),
                              char_start=start, char_end=end),
            text=chunk,
            doc_type="paper",
        ))
    return spans


def single_atom_decompose(proposal_text: str, mission_id: str) -> list[Claim]:
    """Fast Stage-1 stand-in: treat the proposal as one atom. (Real Ollama
    decompose is validated live separately — it produced 5 atoms in 62s — but
    at ~60s/call it dominates wall-clock, so the accuracy run uses one atom to
    focus the measurement on retrieval + review.)"""
    return [Claim(
        claim_id=f"claim_{_uuid.uuid4().hex[:12]}",
        mission_id=mission_id,
        atom_text=proposal_text.strip(),
        status=ClaimStatus.PROPOSED,
        provenance=make_provenance("single_atom"),
    )]


def make_research(errs: list[str], stats: dict):
    """Robust capped research; records retrieval errors into `errs` and retrieval
    stats into `stats` so the caller can tell 'searched, found nothing' from
    'search failed'. S2 is BEST-EFFORT (it 429-bans constantly on the free tier),
    so only a *primary-source* (arXiv) failure with zero spans counts as a true
    retrieval failure — an S2 error alone does not, since arXiv still covered it."""
    def capped_research(claim: Claim, store: Store, fact_store: FactStore) -> ResearchResult:
        t = time.time()
        # REAL Stage-2 query generation: the concept ladder turns the atom into
        # precise keyword queries ("mixture of experts", "sparse gating", ...).
        # Throwing the raw proposal sentence at arXiv keyword-search returns junk
        # (it literally matched the "ATLAS" experiment for a transformer idea) —
        # this is the step that makes retrieval RELEVANT.
        try:
            queries = all_queries(build_ladder(claim.atom_text))
        except Exception as e:  # noqa: BLE001
            errs.append(f"ladder:{type(e).__name__}")
            queries = [claim.atom_text[:200]]
        queries = queries[:6] or [claim.atom_text[:200]]

        client = httpx.Client(timeout=40.0, follow_redirects=True)
        cands = []
        seen_ids: set[str] = set()
        arxiv_ok = False
        try:
            for q in queries:
                if len(seen_ids) >= MAX_CANDS:
                    break
                for attempt in range(ARXIV_RETRIES):
                    try:
                        for c in search_arxiv(q, max_results=3, client=client):
                            if c.paper_id not in seen_ids:
                                seen_ids.add(c.paper_id)
                                cands.append(c)
                        arxiv_ok = True
                        break
                    except Exception as e:  # noqa: BLE001
                        if attempt == ARXIV_RETRIES - 1:
                            errs.append(f"arxiv:{type(e).__name__}")
                        time.sleep(2)
            try:  # S2 best-effort on the most precise (first) query only
                for c in search_semantic_scholar(queries[0], max_results=MAX_CANDS, client=client):
                    if c.paper_id not in seen_ids:
                        seen_ids.add(c.paper_id)
                        cands.append(c)
            except Exception as e:  # noqa: BLE001
                errs.append(f"s2:{type(e).__name__}")
        finally:
            client.close()
        stats["arxiv_ok"] = stats.get("arxiv_ok", False) or arxiv_ok
        stats["queries"] = queries

        seen: set[str] = set()
        pairs = []
        for c in cands:
            if c.paper_id in seen or not (c.abstract or c.title):
                continue
            seen.add(c.paper_id)
            spans = chunk_spans(c.title or "", c.abstract or "", doc_id=c.paper_id)
            if not spans:
                continue
            for span in spans:  # rich multi-sentence chunks, not sentence-1
                store.put(span)
                fact_store.record_span_traced(claim.mission_id, span.span_id, source="retrieval")
                pairs.append((claim.atom_text, span.span_id, span.text))
            if len(seen) >= MAX_CANDS:
                break

        stats["spans"] = stats.get("spans", 0) + len(pairs)
        print(f"      [research {time.time()-t:.0f}s -> q0={queries[0]!r} "
              f"{len(cands)} cands, {len(pairs)} spans, arxiv_ok={arxiv_ok}, errs={errs}]", flush=True)
        return ResearchResult(
            claim=claim,
            loop_result=LoopResult(candidates=tuple(cands), stop_reason="BUDGET", iterations_run=1),
            atom_span_pairs=tuple(pairs),
            queries=tuple(queries),
        )
    return capped_research


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd() / "bench_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "live_scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    ideas = live_ideas()
    print(f"[live] running {len(ideas)} live missions (real arXiv+S2+Ollama)...", flush=True)

    outcomes = []
    reports = {}
    t0 = time.time()
    for i, idea in enumerate(ideas, 1):
        mt = time.time()
        mdir = scratch / idea.idea_id
        mdir.mkdir(parents=True, exist_ok=True)
        prop = mdir / "proposal.md"
        prop.write_text(idea.proposal_text, encoding="utf-8")
        store = Store(mdir / "atlas.db")
        events = EventStore(mdir / "events.jsonl")
        fact_store = FactStore(store, events)
        errs: list[str] = []
        stats: dict = {}
        try:
            artifacts = run_propose(
                str(prop), store, fact_store, events,
                decompose_fn=single_atom_decompose,
                research_fn=make_research(errs, stats),
                review_fn=review_checklist,
            )
            atom_verdicts = [a.verdict.value for a in artifacts.report.atoms]
            pred = rollup(atom_verdicts)
            # A NO_PRIOR_ART is only a *retrieval failure* (not a real negative)
            # when the PRIMARY source (arXiv) failed AND research retrieved zero
            # spans at all. If arXiv worked and returned spans, a NO_PRIOR_ART is
            # a genuine prediction (possibly a false negative from weak review) —
            # NOT a retrieval failure. S2's constant 429s must not mask this.
            spans_retrieved = stats.get("spans", 0)
            if pred == "NO_PRIOR_ART" and spans_retrieved == 0 and not stats.get("arxiv_ok"):
                pred = "RETRIEVAL_FAILED"
            outcomes.append(RunOutcome(idea.idea_id, idea.category, idea.label, pred, atom_verdicts,
                                       error=(",".join(errs) or None)))
            reports[idea.idea_id] = artifacts.report.render_markdown()
            ok = "OK " if pred == idea.label else ("-- " if pred == "RETRIEVAL_FAILED" else "XX ")
            print(f"[live] {i:2d}/{len(ideas)} {ok}{idea.idea_id:32s} "
                  f"label={idea.label:12s} pred={pred:16s} "
                  f"atoms={atom_verdicts} ({time.time()-mt:.0f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            outcomes.append(RunOutcome(idea.idea_id, idea.category, idea.label, "ERROR", [],
                                       error=f"{type(e).__name__}: {e}"))
            print(f"[live] {i:2d}/{len(ideas)} ERR {idea.idea_id}: {type(e).__name__}: {e}", flush=True)
        finally:
            store.close()
        time.sleep(3)  # be gentle with Semantic Scholar's free tier

    dt = time.time() - t0
    s = summarise(outcomes)
    s["wall_seconds"] = dt
    (out_dir / "live_outcomes.json").write_text(
        json.dumps([o.__dict__ for o in outcomes], indent=2), encoding="utf-8")
    (out_dir / "live_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    report = format_report(s, f"Live tier — {len(ideas)} ideas (real arXiv+S2+Ollama, capped retrieval)")
    report += f"\n\n- Wall time: **{dt:.0f}s** ({dt/len(ideas):.0f}s/mission avg)\n"
    (out_dir / "live_report.md").write_text(report, encoding="utf-8")
    # dump a couple of full rendered mission reports for inspection
    sample = "\n\n---\n\n".join(f"### {iid}\n\n{md}" for iid, md in list(reports.items())[:4])
    (out_dir / "live_sample_reports.md").write_text(sample, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()
