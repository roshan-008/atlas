"""Proposal ingestion: markdown / PDF -> plain text (§2)."""

from __future__ import annotations

import importlib
from pathlib import Path


class _LazyPypdf:
    def __getattr__(self, name: str):
        module = importlib.import_module("pypdf")
        return getattr(module, name)


pypdf = _LazyPypdf()


def read_proposal(path: str | Path) -> str:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return _read_pdf(path)
    return path.read_text(encoding="utf-8")


def _read_pdf(path: Path) -> str:
    reader = pypdf.PdfReader(str(path))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)
