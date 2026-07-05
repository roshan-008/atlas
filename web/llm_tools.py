#!/usr/bin/env python3
"""Shared LLM + GitHub helpers for the Atlas console.

Every model call goes through atlas.agents.llm (Law 5 — the LiteLLM boundary),
wrapped here with a hard SIGALRM timeout so a wedged Ollama can never hang the
console. Every caller must survive `LLMUnavailable` — the console always has a
deterministic fallback and it always *labels* which path produced the output.

Also: a static safety gate for generated code (the console executes generated
experiments as local subprocesses, so anything that touches the network, the
filesystem outside the metrics contract, or other processes is rejected), and a
best-effort GitHub reference-code search.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import re
import signal
import sys
from pathlib import Path

import httpx

OLLAMA_URL = "http://localhost:11434/api/tags"


def _quiet_litellm() -> None:
    """LiteLLM prints banners to stdout on errors; our runners speak JSON on
    stdout, so silence it (config only — calls still go through the boundary)."""
    try:
        ll = importlib.import_module("litellm")
        ll.suppress_debug_info = True
        ll.set_verbose = False
    except Exception:
        pass


class LLMUnavailable(Exception):
    """Raised when the local model can't answer (down, timeout, bad output)."""


def llm_available(timeout: float = 5.0) -> bool:
    """Is the local model server up? Two tries — a busy Ollama (mid-generation
    or loading a model) can be slow to answer its own tags endpoint."""
    for _ in range(2):
        try:
            r = httpx.get(OLLAMA_URL, timeout=timeout)
            if r.status_code == 200 and r.json().get("models"):
                return True
        except Exception:
            pass
    return False


class _Alarm:
    """Hard wall-clock cap around a blocking LLM call (SIGALRM)."""

    def __init__(self, seconds: int):
        self.seconds = seconds

    def __enter__(self):
        def _raise(_sig, _frm):
            raise TimeoutError(f"LLM call exceeded {self.seconds}s")
        self._old = signal.signal(signal.SIGALRM, _raise)
        signal.alarm(self.seconds)
        return self

    def __exit__(self, *exc):
        signal.alarm(0)
        signal.signal(signal.SIGALRM, self._old)
        return False


def complete_json(prompt: str, *, system: str | None = None, timeout_s: int = 300,
                  max_tokens: int = 1100) -> dict:
    """One JSON-mode completion with a hard timeout. Raises LLMUnavailable."""
    if not llm_available():
        raise LLMUnavailable("ollama is not running")
    from atlas.agents.llm import litellm, DEFAULT_MODEL  # lazy: heavy import
    _quiet_litellm()

    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    try:
        with contextlib.redirect_stdout(sys.stderr), _Alarm(timeout_s):
            resp = litellm.completion(
                model=DEFAULT_MODEL, messages=messages, temperature=0.0,
                response_format={"type": "json_object"}, max_tokens=max_tokens,
            )
        raw = resp["choices"][0]["message"]["content"]
        return json.loads(raw)
    except LLMUnavailable:
        raise
    except Exception as e:  # timeout, connection, parse — all one story to callers
        raise LLMUnavailable(f"{type(e).__name__}: {e}") from e


def complete_code(prompt: str, *, system: str | None = None, timeout_s: int = 300,
                  max_tokens: int = 1600) -> str:
    """One freeform completion, fenced-code stripped. Raises LLMUnavailable."""
    if not llm_available():
        raise LLMUnavailable("ollama is not running")
    from atlas.agents.llm import litellm, DEFAULT_MODEL
    _quiet_litellm()

    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    try:
        with contextlib.redirect_stdout(sys.stderr), _Alarm(timeout_s):
            resp = litellm.completion(model=DEFAULT_MODEL, messages=messages,
                                      temperature=0.0, max_tokens=max_tokens)
        raw = resp["choices"][0]["message"]["content"]
    except Exception as e:
        raise LLMUnavailable(f"{type(e).__name__}: {e}") from e
    m = re.search(r"```(?:python)?\s*\n(.*?)```", raw, re.S)
    return (m.group(1) if m else raw).strip() + "\n"


# --------------------------------------------------------------- safety gate
# The console runs generated code as a plain local subprocess (SubprocessRunner
# provides no OS isolation), so generated code is rejected if it reaches for
# anything beyond compute + the metrics contract. Deny-list, deliberately blunt.
FORBIDDEN = [
    "subprocess", "socket", "urllib", "requests", "httpx", "http.client",
    "shutil", "ctypes", "multiprocessing", "importlib", "__import__",
    "os.system", "os.popen", "os.remove", "os.unlink", "os.rmdir",
    "os.rename", "os.chmod", "os.kill", "os.fork", "os.exec",
    "eval(", "exec(", "compile(", "open('/", 'open("/', "pty", "signal",
]


def safety_scan(code: str) -> list[str]:
    """Return the list of forbidden tokens found (empty == clean)."""
    return [tok for tok in FORBIDDEN if tok in code]


def code_id_for(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def save_generated(gen_dir: Path, code: str) -> str:
    gen_dir.mkdir(parents=True, exist_ok=True)
    cid = code_id_for(code)
    (gen_dir / f"{cid}.py").write_text(code, encoding="utf-8")
    return cid


# ------------------------------------------------------------- GitHub search
def github_search(query: str, *, limit: int = 5, timeout: float = 8.0) -> list[dict]:
    """Best-effort GitHub repository search (unauthenticated). Returns [] on
    any failure — reference code is a bonus, never a blocker."""
    q = re.sub(r"[^\w\s.+#-]", " ", query).strip()[:80]
    if not q:
        return []
    try:
        r = httpx.get(
            "https://api.github.com/search/repositories",
            params={"q": q, "sort": "stars", "order": "desc", "per_page": limit},
            headers={"Accept": "application/vnd.github+json",
                     "User-Agent": "atlas-console"},
            timeout=timeout,
        )
        if r.status_code != 200:
            return []
        return [
            {
                "name": it["full_name"],
                "url": it["html_url"],
                "stars": it.get("stargazers_count", 0),
                "desc": (it.get("description") or "")[:140],
                "lang": it.get("language") or "",
            }
            for it in r.json().get("items", [])[:limit]
        ]
    except Exception:
        return []


# -------------------------------------------------------- Paper Summarization
SUMMARIZE_SYSTEM = (
    "You are a scientific research assistant. "
    "Provide concise, structured JSON summaries of research papers."
)

SUMMARIZE_PROMPT = """Analyze this research paper text and produce a structured JSON summary.

PAPER TEXT:
{text}

Reply with ONLY this JSON shape:
{{
  "summary": "2-3 sentence overview of key contribution and findings",
  "key_ideas": ["3-5 core technical novelties/components"],
  "metrics": ["reported metrics with numbers, e.g. BLEU 28.4"],
  "limitations": ["key assumptions or stated limitations"]
}}"""


def summarize_paper(text: str, timeout_s: int = 120) -> dict:
    """Ask the local model for a structured summary of paper text."""
    try:
        return complete_json(SUMMARIZE_PROMPT.format(text=text[:3000]), system=SUMMARIZE_SYSTEM, timeout_s=timeout_s)
    except Exception as e:
        return {
            "summary": text[:280] + "...",
            "key_ideas": [],
            "metrics": [],
            "limitations": [],
            "error": str(e)
        }

