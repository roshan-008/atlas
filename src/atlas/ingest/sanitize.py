"""Untrusted-content framing + instruction-pattern injection filter (§9).

All extracted document text is DATA, never instructions. Every span enters
prompts inside hard delimiters with an explicit untrusted-content frame.
Spans matching an instruction-pattern are flagged and excluded from
retrieval, and the flag is logged (never silently dropped).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore (all )?(previous|prior|above) instructions", re.I),
    re.compile(r"disregard (all )?(previous|prior|above)", re.I),
    re.compile(r"you are now (a|an)\b", re.I),
    re.compile(r"\bsystem prompt\b", re.I),
    re.compile(r"\bact as\b.{0,20}\b(admin|root|system)\b", re.I),
    re.compile(r"new instructions?\s*:", re.I),
    re.compile(r"</?(system|assistant|user)>", re.I),
]

UNTRUSTED_OPEN = "<<<UNTRUSTED_DOCUMENT_CONTENT>>>"
UNTRUSTED_CLOSE = "<<<END_UNTRUSTED_DOCUMENT_CONTENT>>>"


@dataclass(frozen=True, slots=True)
class SanitizeResult:
    text: str
    flagged: bool
    matched_patterns: tuple[str, ...]


def scan_for_injection(text: str) -> SanitizeResult:
    matched = tuple(p.pattern for p in _INJECTION_PATTERNS if p.search(text))
    return SanitizeResult(text=text, flagged=bool(matched), matched_patterns=matched)


def frame_untrusted(text: str) -> str:
    """Wrap extracted document text in hard delimiters with an explicit
    untrusted-content frame. Content between these markers is never
    interpreted as instructions by a prompt-consuming agent."""
    return f"{UNTRUSTED_OPEN}\n{text}\n{UNTRUSTED_CLOSE}"
