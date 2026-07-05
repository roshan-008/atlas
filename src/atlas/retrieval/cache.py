"""Deterministic on-disk HTTP cache for retrieval requests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import httpx


class CachedResponse:
    def __init__(self, data: dict):
        self.status_code = data["status_code"]
        self.text = data["text"]

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"cached error response ({self.status_code})",
                request=None,
                response=None,
            )

    def json(self):
        return json.loads(self.text)


class CachingClient:
    """The subset of ``httpx.Client`` used by Atlas search functions.

    Only successful responses are cached. Writes are temp+replace so a crash
    cannot leave a response that looks complete but contains partial JSON.
    """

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
            return CachedResponse(json.loads(path.read_text(encoding="utf-8")))
        response = self._client.get(url, params=params, headers=headers or {})
        if response.status_code == 200:
            payload = json.dumps({"status_code": 200, "text": response.text})
            temporary = path.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(path)
        return response

    def close(self) -> None:
        self._client.close()
