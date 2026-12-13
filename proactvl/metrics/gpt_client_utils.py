"""OpenAI-compatible client shared by the LLM / MLLM judges.

Used by the evaluation metrics (LiveU, FinalQ, MM-TrajQ) and by the RL reward.
Any endpoint that implements the OpenAI Chat Completions API works (OpenAI,
Azure OpenAI's v1 endpoint, vLLM, SGLang, and other compatible servers).

Environment variables:
    OPENAI_API_KEY   API key (required)
    OPENAI_BASE_URL  endpoint URL (optional; defaults to the OpenAI API)
    OPENAI_TIMEOUT   request timeout in seconds (default 120)
    JUDGE_MODEL      judge model name (default "gpt-5.2", the paper's judge)
"""

from __future__ import annotations

import os
import threading

DEFAULT_JUDGE_MODEL = "gpt-5.2"


class LLMError(RuntimeError):
    pass


def is_fatal_judge_error(exc: BaseException) -> bool:
    """True for errors that retrying cannot fix: a missing key, or an endpoint
    that rejects the key, the permissions or the model name."""
    import openai

    return isinstance(exc, (
        LLMError,
        openai.AuthenticationError,
        openai.PermissionDeniedError,
        openai.NotFoundError,
    ))


def raise_judge_unavailable(name: str, exc: BaseException, attempts: int | None = None):
    """Raise ``LLMError`` naming the judge and the configuration to check."""
    when = f" after {attempts} attempts" if attempts else ""
    raise LLMError(
        f"[{name}] judge request failed{when}: {type(exc).__name__}: {str(exc).rstrip('.')}. "
        "Check OPENAI_API_KEY, OPENAI_BASE_URL and JUDGE_MODEL."
    ) from exc


def default_model() -> str:
    """Model name passed to ``chat.completions.create`` by every judge."""
    return os.getenv("JUDGE_MODEL") or DEFAULT_JUDGE_MODEL


def _model_supports_sampling_overrides(model: str) -> bool:
    """gpt-5 / o-series models only accept the default temperature and ignore seed."""
    m = (model or "").lower()
    return not m.startswith(("gpt-5", "gpt5", "o1", "o3", "o4"))


def sampling_kwargs(model: str, *, temperature: float = 0.0, seed: int | None = 42) -> dict:
    """Return the subset of {temperature, seed} that ``model`` accepts."""
    if not _model_supports_sampling_overrides(model):
        return {}
    out = {"temperature": temperature}
    if seed is not None:
        out["seed"] = seed
    return out


def build_client():
    """Build an ``openai.OpenAI`` client from the environment variables above."""
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise LLMError("OPENAI_API_KEY is required for the judge")
    return OpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        timeout=float(os.getenv("OPENAI_TIMEOUT") or 120),
    )


_client = None
_client_lock = threading.Lock()


def get_client():
    """Return the process-wide client, building it on first use."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = build_client()
    return _client


def chat_completion(messages: list[dict], *, model: str,
                    json_object: bool = False,
                    retry_without_json_object: bool = False,
                    **create_kwargs):
    """Send one chat completion and return the reply text.

    ``json_object`` requests ``response_format={"type": "json_object"}``. With
    ``retry_without_json_object``, a JSON-mode request the endpoint rejects as
    a bad request is sent once more without ``response_format``; any other
    exception propagates. Retries beyond that are left to the caller.
    """
    import openai

    create = get_client().chat.completions.create
    if json_object:
        try:
            return create(
                model=model, messages=messages,
                response_format={"type": "json_object"}, **create_kwargs,
            ).choices[0].message.content
        except openai.BadRequestError:
            if not retry_without_json_object:
                raise
    return create(
        model=model, messages=messages, **create_kwargs,
    ).choices[0].message.content
