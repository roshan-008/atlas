"""LiteLLM wrapper: Pydantic-validated structured output, 2-retry cap,
parse-failure logging (§2).

Every agent calls the model ONLY through this module — Law 5: every agent is
replaceable behind its interface, model-agnostic via LiteLLM. No agent
module may import a vendor SDK directly (enforced by tests/test_laws.py).
"""

from __future__ import annotations

import json
import logging
import importlib
from typing import TypeVar

from pydantic import BaseModel, ValidationError

logger = logging.getLogger("atlas.agents.llm")

T = TypeVar("T", bound=BaseModel)

MAX_RETRIES = 2
DEFAULT_MODEL = "ollama_chat/qwen2.5:7b"


class _LazyLiteLLM:
    """Avoid LiteLLM's import-time network metadata fetch for offline CLI commands."""

    def completion(self, **kwargs):
        module = importlib.import_module("litellm")
        return module.completion(**kwargs)


litellm = _LazyLiteLLM()


class StructuredOutputError(Exception):
    """Raised when a model fails to produce valid structured output after
    MAX_RETRIES retries. The parse-failure rate is itself a reported metric
    (§11) — callers should catch this and feed it to the agent scorecard."""


def complete_structured(
    prompt: str,
    response_model: type[T],
    *,
    model: str = DEFAULT_MODEL,
    system: str | None = None,
    temperature: float = 0.0,
) -> T:
    """Call `model` and validate the response against `response_model`.

    Retries up to MAX_RETRIES times on parse/validation failure, feeding the
    error back so the model can self-correct. Every attempt is logged.
    """
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    last_error: Exception | None = None
    raw: str | None = None

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = litellm.completion(
                model=model,
                messages=messages,
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            raw = response["choices"][0]["message"]["content"]
            data = json.loads(raw)
            return response_model.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = e
            logger.warning(
                "structured output parse failure (attempt %d/%d) for %s: %s",
                attempt + 1,
                MAX_RETRIES + 1,
                response_model.__name__,
                e,
            )
            if attempt < MAX_RETRIES:
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"That response was invalid: {e}. "
                            "Reply with ONLY valid JSON matching the required schema, "
                            "no prose, no markdown fences."
                        ),
                    }
                )

    raise StructuredOutputError(
        f"failed to get valid {response_model.__name__} after "
        f"{MAX_RETRIES + 1} attempts: {last_error}"
    )


def complete_text(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    system: str | None = None,
    temperature: float = 0.0,
) -> str:
    """Freeform completion (no structured-output validation) — for prose
    generation (e.g. report sections) where there is no schema to enforce."""
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    response = litellm.completion(model=model, messages=messages, temperature=temperature)
    return response["choices"][0]["message"]["content"]
