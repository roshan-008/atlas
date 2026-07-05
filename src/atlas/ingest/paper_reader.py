"""Bounded paper fetch and extraction; fetched text remains untrusted data."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import httpx
import pypdf

from atlas.ingest.sanitize import SanitizeResult, scan_for_injection

MAX_PDF_BYTES = 50 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class PaperText:
    text: str
    sha256: str
    sanitize: SanitizeResult


def fetch_pdf_text(
    url: str,
    *,
    expected_sha256: str | None = None,
    client: httpx.Client | None = None,
) -> PaperText:
    if not url.startswith("https://"):
        raise ValueError("paper URLs must use https")
    owns = client is None
    client = client or httpx.Client(timeout=60, follow_redirects=True)
    try:
        response = client.get(url)
        response.raise_for_status()
        content = response.content
        if len(content) > MAX_PDF_BYTES:
            raise ValueError("paper exceeds the 50 MiB ingestion cap")
        digest = hashlib.sha256(content).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("paper checksum mismatch")
        reader = pypdf.PdfReader(io.BytesIO(content))
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        return PaperText(text=text, sha256=digest, sanitize=scan_for_injection(text))
    finally:
        if owns:
            client.close()
