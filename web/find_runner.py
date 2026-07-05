#!/usr/bin/env python3
"""LLM-free prior-art finder for the Atlas console.

Reads a research statement on argv/stdin, runs a deterministic multi-provider
literature sweep (arXiv + OpenAlex + Crossref — no Ollama, no HyDE), fuses with
the lexical/SPECTER ranker, and emits JSON: the search stages, ranked papers, a
retrieval-provenance graph (idea → queries → papers), and an Atlas verdict.

Defensive by design: per-provider errors are isolated and a wall-clock budget
caps the sweep so the UI always gets an answer.
"""
from __future__ import annotations

import json
import re
import sys
import time
import pathlib

import httpx

from atlas.retrieval.cache import CachingClient
from atlas.retrieval.providers import default_retrievers
from atlas.retrieval.ids import IdentityIndex
from atlas.retrieval.fuse import fuse_rank

STOP = set("a an the of for to in on with and or is are we our this that using use "
           "via based learn learned learning model models method methods approach "
           "which their its as at by from into over under toward towards".split())
BUDGET_S = 22.0


def make_queries(idea: str) -> list[str]:
    idea = idea.strip()
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]+", idea)
    # acronyms / capitalized method names (VQ-VAE, CelebA, GAN, ...)
    acro = [w for w in words if (w.isupper() and len(w) > 1) or re.search(r"[A-Z].*[A-Z]", w) or "-" in w and w[0].isupper()]
    content = [w for w in words if w.lower() not in STOP and len(w) > 2]
    queries: list[str] = []
    if idea:
        queries.append(idea if len(idea) < 160 else " ".join(content[:12]))
    condensed = " ".join(content[:8])
    if condensed and condensed not in queries:
        queries.append(condensed)
    if acro:
        aq = " ".join(dict.fromkeys(acro))[:80]
        if aq and aq not in queries:
            queries.append(aq)
    return queries[:3]


def build_plan(idea: str, papers: list[dict]) -> dict:
    """Deterministic research execution graph for the proposal. Baselines are
    grounded in the top prior-art the sweep found. Three branch nodes are
    decision points the user can choose to execute first."""
    bl = [p["title"] for p in papers[:2] if p["title"]]
    baseline_txt = "; ".join(t[:42] for t in bl) or "the strongest reported prior method"

    def N(nid, name, action, dep, outs, sc=None, branch=False):
        return {"node_id": nid, "name": name, "action": action, "depends_on": dep,
                "inputs": {}, "outputs": outs, "success_criteria": sc, "branch": branch}

    nodes = [
        N("formalize", "Formalize proposal", "turn the statement into a falsifiable hypothesis with a primary metric", [], ["hypothesis", "metric"]),
        N("data", "Datasets & metrics", "fix datasets, splits and evaluation metrics", ["formalize"], ["dataset"]),
        N("baseline", "Reproduce baselines", f"reproduce prior art as baselines: {baseline_txt}", ["data"], ["baseline_scores"]),
        N("implement", "Implement method", "implement the proposed method with pinned deterministic seeds", ["formalize"], ["method"]),
        N("train", "Run method", "train and evaluate the method against the baselines", ["implement", "data"], ["method_scores"]),
        N("abl", "Ablation branch", "remove each proposed component and re-evaluate its contribution", ["train"], ["ablation_scores"], "each component contributes beyond tolerance", True),
        N("scale", "Scaling branch", "vary model / data size to test whether the trend holds", ["train"], ["scaling_curve"], "the trend is monotone", True),
        N("robust", "Robustness branch", "seed sweep + data-slice / error-slice analysis", ["train"], ["robustness"], "result is stable across seeds and slices", True),
        N("evaluate", "Statistical comparison", "paired tests vs baselines with confidence intervals and effect sizes", ["baseline", "abl", "scale", "robust"], ["comparison"]),
        N("analyze", "Decision & write-up", "deviation analysis, decision, and follow-up hypotheses", ["evaluate"], ["report"]),
    ]
    return {"nodes": nodes, "branches": ["abl", "scale", "robust"]}


def verdict(ranked) -> tuple[str, str]:
    if not ranked:
        return "NO_PRIOR_ART_FOUND_IN_SCOPE", "No sufficiently related literature surfaced for this statement."
    top = ranked[0].similarity
    strong = sum(1 for r in ranked[:5] if r.similarity >= 0.55)
    if top >= 0.62 or strong >= 2:
        return "PRIOR_ART_FOUND", "Closely matching prior work exists — the idea is substantially covered by the literature below."
    if top >= 0.42:
        return "PARTIALLY_COVERED", "Related work exists and covers parts of the idea; the specific combination may still be open."
    return "NO_PRIOR_ART_FOUND_IN_SCOPE", "Only loosely related work surfaced within the searched scope — no direct prior art found."


def main() -> None:
    idea = (sys.argv[1] if len(sys.argv) > 1 else sys.stdin.read()).strip()
    if not idea:
        print(json.dumps({"error": "empty statement"})); return

    queries = make_queries(idea)
    t0 = time.time()
    stages: list[dict] = []
    idx = IdentityIndex()
    seen: dict[str, object] = {}
    query_rankings: list[list[str]] = []
    found_by: dict[str, set[int]] = {}  # paper key -> set of query indices

    with httpx.Client(timeout=8.0, follow_redirects=True) as raw:
        client = CachingClient(raw, pathlib.Path("/tmp/atlas_find_cache"))
        for qi, q in enumerate(queries):
            for retriever in default_retrievers():
                if time.time() - t0 > BUDGET_S:
                    break
                name = getattr(retriever, "name", getattr(retriever, "__name__", "provider"))
                try:
                    cands = retriever.search(q, max_results=8, client=client)
                except Exception as e:  # isolate a flaky provider
                    stages.append({"query": q, "provider": str(name), "found": 0, "error": type(e).__name__})
                    continue
                ranking = []
                for c in cands:
                    k = idx.add(c)
                    ranking.append(k)
                    seen.setdefault(k, c)
                    found_by.setdefault(k, set()).add(qi)
                if ranking:
                    query_rankings.append(ranking)
                stages.append({"query": q, "provider": str(name), "found": len(cands)})

        ranked = fuse_rank(idea, list(seen.values()), query_rankings=query_rankings, key_fn=idx.resolve)

    ranked = [r for r in ranked if (r.candidate.title or "").strip()][:12]
    verd, verd_note = verdict(ranked)

    papers = []
    for r in ranked:
        c = r.candidate
        aid = getattr(c, "arxiv_key", lambda: None)() or c.paper_id
        url = (f"https://arxiv.org/abs/{aid}" if c.source == "arxiv" and aid else
               (f"https://doi.org/{c.doi}" if getattr(c, "doi", None) else None))
        papers.append({
            "rank": r.rank, "title": c.title, "id": aid, "source": c.source,
            "published": getattr(c, "published", None), "doi": getattr(c, "doi", None),
            "url": url, "score": round(r.score, 3), "similarity": round(r.similarity, 3),
            "cited_by": r.cited_by, "abstract": (getattr(c, "abstract", "") or "")[:280],
        })

    # retrieval-provenance graph: idea -> queries -> papers
    nodes = [{"id": "idea", "kind": "idea", "label": idea[:48]}]
    for qi, q in enumerate(queries):
        nodes.append({"id": f"q{qi}", "kind": "query", "label": q[:40]})
    edges = [{"from": "idea", "to": f"q{qi}"} for qi in range(len(queries))]
    for p in papers:
        nodes.append({"id": "p" + str(p["rank"]), "kind": "paper", "label": p["title"][:40],
                      "score": p["score"], "similarity": p["similarity"], "cited_by": p["cited_by"]})
    # connect papers to the queries that retrieved them
    for pi, r in enumerate(ranked):
        k = idx.resolve(r.candidate)
        qs = found_by.get(k) or {0}
        for qi in qs:
            edges.append({"from": f"q{qi}", "to": "p" + str(papers[pi]["rank"])})

    print(json.dumps({
        "idea": idea, "queries": queries, "elapsed_s": round(time.time() - t0, 1),
        "pool_size": len(seen), "stages": stages,
        "verdict": verd, "verdict_note": verd_note,
        "papers": papers, "graph": {"nodes": nodes, "edges": edges},
        "plan": build_plan(idea, papers),
    }))


if __name__ == "__main__":
    main()
