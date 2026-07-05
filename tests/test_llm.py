from unittest.mock import patch

import pytest
from pydantic import BaseModel

from atlas.agents.llm import StructuredOutputError, complete_structured, complete_text


class Atom(BaseModel):
    text: str
    confidence: float


def _fake_response(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def test_complete_structured_returns_validated_model():
    with patch("atlas.agents.llm.litellm.completion") as mock_completion:
        mock_completion.return_value = _fake_response('{"text": "flow matching", "confidence": 0.9}')
        result = complete_structured("decompose this proposal", Atom)
    assert result == Atom(text="flow matching", confidence=0.9)
    mock_completion.assert_called_once()


def test_complete_structured_retries_on_invalid_json_then_succeeds():
    with patch("atlas.agents.llm.litellm.completion") as mock_completion:
        mock_completion.side_effect = [
            _fake_response("not json at all"),
            _fake_response('{"text": "retry worked", "confidence": 0.5}'),
        ]
        result = complete_structured("decompose", Atom)
    assert result.text == "retry worked"
    assert mock_completion.call_count == 2


def test_complete_structured_raises_after_exhausting_retries():
    with patch("atlas.agents.llm.litellm.completion") as mock_completion:
        mock_completion.return_value = _fake_response("still not json")
        with pytest.raises(StructuredOutputError):
            complete_structured("decompose", Atom)
    assert mock_completion.call_count == 3  # 1 initial + 2 retries (MAX_RETRIES)


def test_complete_structured_rejects_schema_mismatch():
    with patch("atlas.agents.llm.litellm.completion") as mock_completion:
        mock_completion.return_value = _fake_response('{"wrong_field": 1}')
        with pytest.raises(StructuredOutputError):
            complete_structured("decompose", Atom)


def test_complete_text_returns_raw_content():
    with patch("atlas.agents.llm.litellm.completion") as mock_completion:
        mock_completion.return_value = _fake_response("free-form prose output")
        result = complete_text("summarize this")
    assert result == "free-form prose output"


def test_complete_structured_passes_system_prompt_through():
    with patch("atlas.agents.llm.litellm.completion") as mock_completion:
        mock_completion.return_value = _fake_response('{"text": "x", "confidence": 1.0}')
        complete_structured("prompt", Atom, system="you are a decomposer")
    _, kwargs = mock_completion.call_args
    assert kwargs["messages"][0] == {"role": "system", "content": "you are a decomposer"}
