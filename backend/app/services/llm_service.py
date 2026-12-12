from __future__ import annotations

import json
import logging
import time
from typing import Callable

import httpx

from app.config.settings import get_settings

settings = get_settings()
logger = logging.getLogger("app.llm")

JSON_MODE_MAX_TOKENS = 1024


class LLMGenerationError(RuntimeError):
    """Raised when the configured LLM backend fails to produce a response."""


def generate_chat_completion(messages: list[dict[str, str]], *, json_mode: bool = False, temperature: float = 0.2) -> str:
    """Generate a chat completion from the configured LLM backend.

    `messages` is a plain list of {"role": "system"|"user"|"assistant", "content": str}
    dicts — the shape every major chat API (Ollama, Anthropic, OpenAI) uses — and the
    return value is a plain string. Callers never see anything Ollama-specific, so
    swapping the backend later (e.g. to the Anthropic or OpenAI API) means rewriting
    the body of this one function, not any caller.

    `json_mode=True` asks the backend to constrain its output to valid JSON (Ollama's
    `format: "json"`) — callers still parse and validate the result themselves, this
    just removes the "prose wrapped around the JSON" failure mode for the structured
    extraction prompts (equations, methods list) that need reliably parseable output.

    `temperature` defaults to 0.2 (already fairly deterministic for every existing
    caller) but can be lowered further for tasks where inventing unsupported detail
    is worse than a flatter, more repetitive answer — equation reconstruction being
    the clearest case: a model that's even slightly more "creative" here tends to
    fill in plausible-looking but unsupported terms (e.g. a stray sigmoid/tanh) the
    source text never mentions.

    Currently backed by a local Ollama server (see OLLAMA_BASE_URL / OLLAMA_MODEL).
    Every call is logged with latency and token counts — the closest local-model
    equivalent of "cost" (Ollama itself is free to run; token volume is what a
    hosted-API swap would actually be billed on).
    """
    options: dict = {"temperature": temperature, "num_ctx": settings.ollama_num_ctx}
    if json_mode:
        # In JSON mode Llama 3 can loop inside a string and never close the
        # object: one equation-explanation call repeated "\textstyle" until the
        # 300 s request timeout (reproduced twice on the same equation; with a
        # 4096-token bound it stopped after 64 s). Normal answers here are
        # 90-250 tokens, so this cap turns a runaway into a quick invalid-JSON
        # reply that every json_mode caller already handles.
        options["num_predict"] = JSON_MODE_MAX_TOKENS
    start = time.perf_counter()
    try:
        response = httpx.post(
            f"{settings.ollama_base_url}/api/chat",
            json={
                "model": settings.ollama_model,
                "messages": messages,
                "stream": False,
                "options": options,
                **({"format": "json"} if json_mode else {}),
                **({"keep_alive": settings.ollama_keep_alive} if settings.ollama_keep_alive else {}),
            },
            timeout=settings.llm_request_timeout_seconds,
        )
        response.raise_for_status()
    except httpx.HTTPError as error:
        elapsed = time.perf_counter() - start
        logger.warning("llm_call_failed model=%s elapsed_s=%.2f error=%s", settings.ollama_model, elapsed, error)
        raise LLMGenerationError(f"Ollama request failed: {error}") from error

    elapsed = time.perf_counter() - start
    body = response.json()
    content = body.get("message", {}).get("content")
    if not content:
        logger.warning("llm_call_empty_response model=%s elapsed_s=%.2f", settings.ollama_model, elapsed)
        raise LLMGenerationError(f"Ollama returned an empty response: {body}")

    prompt_tokens = body.get("prompt_eval_count")
    completion_tokens = body.get("eval_count")
    total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
    logger.info(
        "llm_call model=%s elapsed_s=%.2f prompt_tokens=%s completion_tokens=%s total_tokens=%s",
        settings.ollama_model,
        elapsed,
        prompt_tokens,
        completion_tokens,
        total_tokens,
    )
    return content


def stream_chat_completion(
    messages: list[dict[str, str]], *, temperature: float = 0.2, on_token: Callable[[str], None]
) -> str:
    """Same request as generate_chat_completion (plain text, same options), but
    with Ollama's streaming on: `on_token` gets each piece of text as the model
    writes it, and the full text is returned at the end — so callers can show
    the answer appearing word by word and still check the whole answer after.
    Used only by the chat stream endpoint (CHAT_STREAMING)."""
    options: dict = {"temperature": temperature, "num_ctx": settings.ollama_num_ctx}
    start = time.perf_counter()
    pieces: list[str] = []
    final: dict = {}
    try:
        with httpx.stream(
            "POST",
            f"{settings.ollama_base_url}/api/chat",
            json={
                "model": settings.ollama_model,
                "messages": messages,
                "stream": True,
                "options": options,
                **({"keep_alive": settings.ollama_keep_alive} if settings.ollama_keep_alive else {}),
            },
            timeout=settings.llm_request_timeout_seconds,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                piece = (chunk.get("message") or {}).get("content") or ""
                if piece:
                    pieces.append(piece)
                    try:
                        on_token(piece)
                    except Exception:  # a display problem must never stop the answer
                        logger.exception("llm_stream_on_token_failed")
                if chunk.get("done"):
                    final = chunk
                    break
    except (httpx.HTTPError, ValueError) as error:
        elapsed = time.perf_counter() - start
        logger.warning("llm_stream_failed model=%s elapsed_s=%.2f error=%s", settings.ollama_model, elapsed, error)
        raise LLMGenerationError(f"Ollama request failed: {error}") from error

    content = "".join(pieces)
    elapsed = time.perf_counter() - start
    if not content:
        raise LLMGenerationError("Ollama returned an empty response")
    logger.info(
        "llm_call_stream model=%s elapsed_s=%.2f prompt_tokens=%s completion_tokens=%s",
        settings.ollama_model,
        elapsed,
        final.get("prompt_eval_count"),
        final.get("eval_count"),
    )
    return content
