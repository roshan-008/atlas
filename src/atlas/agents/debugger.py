"""Code-only debugger agent: failing run in, minimal patch proposal out.

Scope contract (deliberately narrow): this agent debugs *experiment code*.
It never touches success criteria, plausibility bounds, budgets, specs, or
data — an agent that can "fix" a failing experiment by loosening its success
criteria is a fraud machine, not a debugger. The scope is enforced twice:
in the prompt, and structurally here (a proposal may only name a file it was
shown; patches are returned as proposals, never applied — Law 7 keeps
execution behind pre-registered gates).

Like every agent, it lives behind the LiteLLM boundary (Law 5) and is
replaceable: the kernel never imports it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from atlas.agents.llm import DEFAULT_MODEL, complete_structured
from atlas.execution.runner import RawRun

_MAX_LOG_CHARS = 6000
_MAX_FILE_CHARS = 12000


class DebuggerScopeError(Exception):
    """The model tried to step outside the debug-code-only contract."""


class PatchProposal(BaseModel):
    """A minimal, reviewable fix for one failing piece of experiment code."""

    diagnosis: str = Field(description="one-paragraph root-cause statement")
    root_cause_file: str = Field(description="the ONE provided file the bug lives in")
    patched_snippet: str = Field(
        description="corrected code for the smallest region that must change"
    )
    original_snippet: str = Field(
        default="", description="the exact code being replaced, verbatim"
    )
    is_code_fix: bool = Field(
        description="true ONLY if the fix changes code; false if the failure is "
        "environmental/data/spec-level and no code change is appropriate"
    )
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


_SYSTEM_PROMPT = (
    "You are a code debugger for a research experiment platform. You are given "
    "a failing run (exit code, traceback/logs) and the source files that were "
    "executed. Your ONLY job is to find the code defect and propose the "
    "smallest possible fix.\n"
    "Hard rules:\n"
    "- Debug CODE ONLY. Never propose changing experiment success criteria, "
    "thresholds, budgets, specs, datasets, or expected results to make a "
    "failure pass. If the failure is not a code defect, say so via "
    "is_code_fix=false instead of inventing a change.\n"
    "- root_cause_file MUST be one of the file paths you were given.\n"
    "- original_snippet must be copied VERBATIM from the provided source.\n"
    "- Prefer the minimal change; do not refactor, rename, or 'improve' "
    "working code."
)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[-limit:]


def propose_patch(
    run: RawRun,
    code_files: dict[str, str],
    *,
    model: str = DEFAULT_MODEL,
) -> PatchProposal:
    """Diagnose a failing run and propose a minimal code patch.

    `code_files` maps path -> source for the code that actually ran; the
    proposal is structurally confined to those files. The returned proposal is
    advice for a human (or a gated apply step) — this function never writes."""
    if run.exit_code == 0 and not run.infra_error:
        raise ValueError("run did not fail; nothing to debug")
    if not code_files:
        raise ValueError("no code files provided; a code-only debugger needs code")

    files_block = "\n\n".join(
        f"=== FILE: {path} ===\n{_clip(source, _MAX_FILE_CHARS)}"
        for path, source in code_files.items()
    )
    failure_block = (
        f"exit_code: {run.exit_code}\n"
        f"infra_error: {run.infra_error or 'none'}\n"
        f"logs (tail):\n{_clip(run.logs or '', _MAX_LOG_CHARS)}"
    )
    prompt = (
        "A run of the experiment code below failed. Find the code defect and "
        "propose the minimal patch.\n\n"
        f"--- FAILURE ---\n{failure_block}\n\n"
        f"--- SOURCE ---\n{files_block}\n\n"
        'Respond with JSON: {"diagnosis": "...", "root_cause_file": "...", '
        '"patched_snippet": "...", "original_snippet": "...", '
        '"is_code_fix": true/false, "confidence": 0.0-1.0}'
    )
    proposal = complete_structured(
        prompt, PatchProposal, model=model, system=_SYSTEM_PROMPT
    )

    # Structural scope enforcement — the prompt asks, the code verifies.
    if proposal.is_code_fix and proposal.root_cause_file not in code_files:
        raise DebuggerScopeError(
            f"debugger named {proposal.root_cause_file!r}, which was not a "
            "provided source file"
        )
    if (
        proposal.is_code_fix
        and proposal.original_snippet
        and proposal.original_snippet not in code_files.get(proposal.root_cause_file, "")
    ):
        raise DebuggerScopeError(
            "original_snippet is not verbatim from the named file — refusing "
            "an unanchored patch"
        )
    return proposal
