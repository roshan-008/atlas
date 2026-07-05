"""Automatic provenance construction (§2, Law 3).

Every kernel object must carry a Provenance. This module is the single place
that builds one, so hashing (prompt, inputs) and git-sha resolution never get
hand-rolled inconsistently at call sites.
"""

from __future__ import annotations

import hashlib
import subprocess
from datetime import datetime, timezone
from functools import lru_cache

from atlas.kernel.objects import Provenance


def _hash_text(text: str | None) -> str | None:
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _resolve_git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def make_provenance(
    created_by: str,
    prompt: str | None = None,
    inputs: str | None = None,
    parent_event_id: str | None = None,
) -> Provenance:
    """Build a Provenance with auto-resolved git sha and content hashes.

    `created_by` is a model id ("deepseek-chat", "ollama:qwen2.5:7b") or a
    fixed sentinel ("system", "human"). `prompt`/`inputs` are hashed, never
    stored verbatim, so provenance stays cheap to persist.
    """
    return Provenance(
        created_at=datetime.now(timezone.utc).isoformat(),
        created_by=created_by,
        git_sha=_resolve_git_sha(),
        parent_event_id=parent_event_id,
        prompt_hash=_hash_text(prompt),
        inputs_hash=_hash_text(inputs),
    )
