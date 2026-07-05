from unittest.mock import patch

import pytest

from atlas.agents.debugger import (
    DebuggerScopeError,
    PatchProposal,
    propose_patch,
)
from atlas.execution.runner import RawRun

_CODE = {"exp.py": "def rate(hits, total):\n    return hits / total\n"}
_FAILING = RawRun(
    run_id="r1",
    logs="Traceback (most recent call last):\n  ...\nZeroDivisionError: division by zero",
    exit_code=1,
)


def _proposal(**overrides) -> PatchProposal:
    fields = dict(
        diagnosis="division by zero when total == 0",
        root_cause_file="exp.py",
        patched_snippet="    return hits / total if total else 0.0",
        original_snippet="    return hits / total",
        is_code_fix=True,
        confidence=0.9,
    )
    fields.update(overrides)
    return PatchProposal(**fields)


def test_propose_patch_happy_path():
    with patch(
        "atlas.agents.debugger.complete_structured", return_value=_proposal()
    ) as mock_call:
        proposal = propose_patch(_FAILING, _CODE)
    assert proposal.root_cause_file == "exp.py"
    assert proposal.is_code_fix
    prompt = mock_call.call_args.args[0]
    assert "ZeroDivisionError" in prompt
    assert "exp.py" in prompt


def test_refuses_to_debug_a_passing_run():
    healthy = RawRun(run_id="r2", exit_code=0)
    with pytest.raises(ValueError):
        propose_patch(healthy, _CODE)


def test_refuses_without_code():
    with pytest.raises(ValueError):
        propose_patch(_FAILING, {})


def test_scope_error_when_model_names_unknown_file():
    bad = _proposal(root_cause_file="success_criteria.json")
    with patch("atlas.agents.debugger.complete_structured", return_value=bad):
        with pytest.raises(DebuggerScopeError):
            propose_patch(_FAILING, _CODE)


def test_scope_error_when_original_snippet_not_verbatim():
    bad = _proposal(original_snippet="return hits // total")
    with patch("atlas.agents.debugger.complete_structured", return_value=bad):
        with pytest.raises(DebuggerScopeError):
            propose_patch(_FAILING, _CODE)


def test_non_code_failure_is_allowed_to_decline():
    declined = _proposal(
        is_code_fix=False, root_cause_file="", original_snippet="", patched_snippet="",
        diagnosis="host ran out of disk; not a code defect",
    )
    with patch("atlas.agents.debugger.complete_structured", return_value=declined):
        proposal = propose_patch(_FAILING, _CODE)
    assert not proposal.is_code_fix
