#!/usr/bin/env python3
"""Enhanced replication runner for the Atlas console.

Reads JSON on stdin:
  {"paper": "text or arXiv URL", "observed": "optional observed metrics JSON"}

Performs:
1. If 'paper' is an arXiv URL or ID, fetches full metadata via paper_fetcher.
2. Runs atlas.replication.workflow.replicate_paper to extract contract, metrics, and deviations.
3. Classifies the paper into a task_family (VAE, sequence, RL/dreamer, quantization, graph, etc.).
4. Builds a family-specific execution graph (DAG) tailored for that architecture.
5. Searches GitHub for reference implementation repositories.
6. Asks the local LLM for a structured summary (if available).
7. Emits full JSON bundle for the UI.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from atlas.replication.workflow import replicate_paper
from paper_fetcher import fetch_paper, extract_arxiv_id
from task_family import classify, meta
from find_runner import build_plan
from llm_tools import github_search, summarize_paper


def run_replication(paper_input: str, observed_json: str = "") -> dict:
    paper_input = paper_input.strip()
    fetch_meta = None

    # Check if input is an arXiv URL or ID
    arxiv_id = extract_arxiv_id(paper_input)
    if arxiv_id:
        fetch_meta = fetch_paper(paper_input)
        if "error" not in fetch_meta:
            paper_text = fetch_meta["text"]
        else:
            paper_text = paper_input
    else:
        paper_text = paper_input

    # Write paper text to a temp file for replicate_paper
    with tempfile.TemporaryDirectory() as tmpdir:
        paper_file = Path(tmpdir) / "paper.md"
        paper_file.write_text(paper_text, encoding="utf-8")

        obs_file = None
        if observed_json.strip():
            obs_file = Path(tmpdir) / "observed.json"
            obs_file.write_text(observed_json.strip(), encoding="utf-8")

        # Run core replication workflow
        report = replicate_paper(
            paper_file,
            observed_path=obs_file,
            proxy_run=(obs_file is None),
        )

    # Convert report to dict
    from dataclasses import asdict
    report_dict = asdict(report)

    title = report.target.title or (fetch_meta.get("title") if fetch_meta else paper_text[:80])
    family = classify(paper_text + " " + title)
    family_metadata = meta(family)

    # Build family-tailored execution plan (DAG)
    # Convert report metrics/target into paper hits format for build_plan
    fake_papers = [{"title": title, "similarity": 1.0}]
    plan = build_plan(title, fake_papers, family)

    # Search GitHub for reference repos
    gh_query = title[:70]
    repos = github_search(gh_query) or []

    # Get structured LLM summary
    llm_summary = summarize_paper(paper_text)

    return {
        "report": report_dict,
        "fetch_meta": fetch_meta,
        "family": family,
        "family_label": family_metadata["label"],
        "family_plan": plan,
        "github": repos,
        "llm_summary": llm_summary,
    }


def main() -> None:
    raw = sys.stdin.read() or "{}"
    try:
        data = json.loads(raw)
    except Exception:
        data = {}

    paper_input = str(data.get("paper", "")).strip()
    observed_json = str(data.get("observed", "")).strip()

    if not paper_input:
        print(json.dumps({"error": "paper text or URL required"}))
        return

    try:
        out = run_replication(paper_input, observed_json)
        print(json.dumps(out))
    except Exception as e:
        print(json.dumps({"error": f"Replication failed: {e}"}))


if __name__ == "__main__":
    main()
