"""Shared infrastructure for live GROUND_TRUTH sweeps (stage1_filter, expb,
compose, and whatever arm 5 becomes).

Two problems recurred independently across those scripts:

1. No checkpointing: results only get written to disk after the *entire*
   concept loop finishes, so a crash on concept 19/37 (arXiv 503, S2 429,
   read timeout — all observed live) throws away 1-18. `checkpointed_sweep`
   appends one JSON line per completed item and skips already-done keys on
   restart, so a crash costs minutes, not hours.
2. No response cache: three restarts of the same sweep re-issue the exact
   same arXiv/S2 requests three times, which is both slow and, worse, makes
   re-scoring non-deterministic across attempts if an API's answer drifts
   mid-session. `CachingClient` fixes both — same interface as httpx.Client
   for the subset `atlas.retrieval.search` calls (`.get(url, params=,
   headers=)`), backed by one JSON file per request on disk.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import httpx


def checkpointed_sweep(
    items: list,
    key_fn: Callable[[Any], str],
    eval_fn: Callable[[Any], dict],
    out_path: Path,
    config: dict,
) -> list[dict]:
    """Run eval_fn(item) for each item not already recorded in out_path,
    appending one JSON line per result as it completes. Resumable: on
    restart, items whose key_fn(item) is already present are skipped.

    out_path's first line is a `{"_config": config}` header. A resume whose
    config differs from the one passed here raises — silently merging a
    `--seeds 5` run with a `--seeds 3` run is exactly the kind of
    contamination pre-registration exists to prevent. A malformed trailing
    line (a mid-write crash) is tolerated and dropped rather than raising.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if out_path.exists() and out_path.stat().st_size > 0:
        lines = out_path.read_text().splitlines()
        header = json.loads(lines[0])
        if header.get("_config") != config:
            raise ValueError(
                f"resume config mismatch at {out_path}: existing run used "
                f"{header.get('_config')!r}, this call passed {config!r}. "
                "Use a new out_path (or delete the old one) rather than mix runs."
            )
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break  # partial final line from a mid-write crash — drop it
            done[row["_key"]] = row
    else:
        out_path.write_text(json.dumps({"_config": config}) + "\n")

    with out_path.open("a") as f:
        for item in items:
            key = key_fn(item)
            if key in done:
                continue
            row = eval_fn(item)
            row["_key"] = key
            f.write(json.dumps(row) + "\n")
            f.flush()
            done[key] = row

    return [done[key_fn(item)] for item in items]


class _CachedResponse:
    def __init__(self, data: dict):
        self.status_code = data["status_code"]
        self.text = data["text"]

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"cached error response ({self.status_code})", request=None, response=None
            )

    def json(self):
        return json.loads(self.text)


class CachingClient:
    """Drop-in for the `client` param `atlas.retrieval.search` functions
    accept: they only ever call `.get(url, params=, headers=)`, check
    `.status_code`, call `.raise_for_status()`, and read `.text`/`.json()`.

    Only 200 responses are cached — throttled (429/503) and error responses
    always hit the network, since caching a throttle response would make it
    permanent. Cache key is the URL + sorted params (headers, e.g. the S2 API
    key, don't affect the response content and are excluded from the key)."""

    def __init__(self, client: httpx.Client, cache_dir: Path):
        self._client = client
        self._dir = cache_dir
        self._dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, url: str, params: dict) -> Path:
        key = hashlib.sha256(
            f"{url}?{json.dumps(params, sort_keys=True)}".encode()
        ).hexdigest()
        return self._dir / f"{key}.json"

    def get(self, url: str, params: dict | None = None, headers: dict | None = None):
        params = params or {}
        path = self._cache_path(url, params)
        if path.exists():
            return _CachedResponse(json.loads(path.read_text()))
        resp = self._client.get(url, params=params, headers=headers or {})
        if resp.status_code == 200:
            path.write_text(json.dumps({"status_code": resp.status_code, "text": resp.text}))
        return resp

    def close(self) -> None:
        self._client.close()
