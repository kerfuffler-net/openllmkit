"""Mock provider data: the CallRecord call-log entry, the six built-in mock models and the default canned responses (text, usage, chat, complete body, stream chunks).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from dataclasses import dataclass

from llmkit.messages import Message
from llmkit.model_info import ModelInfo
from llmkit.types import ChatResponse, MediaBlock, StreamChunk, empty_usage

if TYPE_CHECKING:
    from llmkit.types import ResponseSchema


# ---------------------------------------------------------------------------
# CallRecord — typed call log entry
# ---------------------------------------------------------------------------


@dataclass
class CallRecord:
    """One recorded call to the mock provider.

    Fields that don't apply to a given method are ``None``.
    Use ``record.method`` to discriminate between call types.

    - ``response`` is set on success (the returned ``ChatResponse``).
    - ``raised_error`` is set on failure (the exception that was raised).
    - The record is appended **before** error checks, so failed calls
      are visible in ``self.calls``.
    """

    method: str
    """Which method was called: ``"complete"``, ``"complete_stream"``,
    ``"acomplete"``, ``"acomplete_stream"``, ``"embed"``,
    ``"aembed"``, ``"list_models"``, ``"list_models_full"``,
    ``"generate_image"``, ``"agenerate_image"``,
    ``"generate_audio"``, ``"agenerate_audio"``, ``"close"``."""

    model: str | None = None
    messages: list[Message] | None = None
    options: dict[str, Any] | None = None
    format_schema: "dict[str, Any] | ResponseSchema | None" = None
    tools: list[Any] | None = None
    tool_choice: Any | None = None
    seed: int | None = None
    stop: list[str] | None = None
    texts: list[str] | None = None
    """For ``embed`` / ``aembed`` only."""

    inputs: tuple[tuple[bytes, str], ...] | None = None
    """The edit face's resolved input pair — (image bytes, sniffed
    mime) when the caller passed one; ``None`` is the generation
    face."""

    response: Any = None
    """The value returned on success: a ``ChatResponse`` for
    complete/acomplete, ``list[list[float]]`` for embed/aembed, a list
    for list_models/list_models_full. ``None`` for streaming methods
    or if the call raised an error."""

    raised_error: BaseException | None = None
    """The exception raised on failure. ``None`` on success."""

    include_reasoning: bool | None = None
    """The request knob's recorded value (the strip law's record face)."""

    structured_output: bool | None = None
    """The request knob's recorded value (None = not set)."""


# ---------------------------------------------------------------------------
# Mock models — the six predefined ModelInfo entries (canvas carries the
# edit face, sketch deliberately does not: the two-generation rows are
# the edit gate's live refusal face)
# ---------------------------------------------------------------------------

_MOCK_MODELS: tuple[ModelInfo, ...] = (
    ModelInfo(
        id="helmsman",
        provider="mock",
        family="mock",
        display_name="Helmsman",
        context_window=128_000,
        max_output_tokens=8192,
        capabilities={
            "completion": True,
            "vision": True,
            "embedding": False,
            "tool_use": True,
            "thinking": False,
            "code_execution": False,
            "structured_output": True,
            "audio_transcribe": False,
            "audio_speak": False,
            "pdf": False,
        },
    ),
    ModelInfo(
        id="navigator",
        provider="mock",
        family="mock",
        display_name="Navigator",
        context_window=200_000,
        max_output_tokens=8192,
        capabilities={
            "completion": True,
            "vision": False,
            "embedding": False,
            "tool_use": True,
            "thinking": True,
            "code_execution": False,
            "structured_output": False,
            "audio_transcribe": False,
            "audio_speak": False,
            "pdf": False,
        },
    ),
    ModelInfo(
        id="lookout",
        provider="mock",
        family="mock",
        display_name="Lookout",
        context_window=128_000,
        max_output_tokens=4096,
        capabilities={
            "completion": True,
            "vision": False,
            "embedding": False,
            "tool_use": True,
            "thinking": False,
            "code_execution": False,
            "structured_output": False,
            "audio_transcribe": False,
            "audio_speak": False,
            "pdf": False,
        },
    ),
    ModelInfo(
        id="compass",
        provider="mock",
        family="mock",
        display_name="Compass",
        context_window=None,
        max_output_tokens=None,
        capabilities={
            "completion": False,
            "vision": False,
            "embedding": True,
            "tool_use": False,
            "thinking": False,
            "code_execution": False,
            "structured_output": False,
            "audio_transcribe": False,
            "audio_speak": False,
            "pdf": False,
        },
    ),
    ModelInfo(
        id="canvas",
        provider="mock",
        family="mock",
        display_name="Canvas",
        context_window=32_000,
        max_output_tokens=4096,
        capabilities={
            "completion": True,
            "vision": False,
            "embedding": False,
            "tool_use": False,
            "thinking": False,
            "code_execution": False,
            "structured_output": False,
            "audio_transcribe": False,
            "audio_speak": False,
            "pdf": False,
            "image_output": True,
            "image_edit": True,
            "audio_output": True,
        },
    ),
    ModelInfo(
        id="sketch",
        provider="mock",
        family="mock",
        display_name="Sketch",
        context_window=32_000,
        max_output_tokens=4096,
        capabilities={
            "completion": True,
            "vision": False,
            "embedding": False,
            "tool_use": False,
            "thinking": False,
            "code_execution": False,
            "structured_output": False,
            "audio_transcribe": False,
            "audio_speak": False,
            "pdf": False,
            "image_output": True,
        },
    ),
)


_MOCK_MODEL_IDS: tuple[str, ...] = tuple(m.id for m in _MOCK_MODELS)


# ---------------------------------------------------------------------------
# Default deterministic response pieces -- one home (the same
# construction appeared three times: the mock HTTP client's body
# builder and both complete twins' callable-returned-None fallback)
# ---------------------------------------------------------------------------


def _default_image_media() -> "list[MediaBlock]":
    """The default deterministic generated-media face: one small PNG
    (an 8-byte header-shaped payload -- the bytes' identity, not their
    length, is the contract; consumers write them out or hash them)."""
    return [MediaBlock(media_type="image/png", data=b"\\x89PNG\\r\\nmock\\n")]


def _default_music_media() -> "list[MediaBlock]":
    """The default deterministic music face: one small audio/mpeg
    block (the bytes' identity, not their length, is the contract)."""
    return [MediaBlock(media_type="audio/mpeg", data=b"mock-music\n")]


def _default_mock_text(model: str, prompt: str) -> str:
    """The default response text: model name + first 50 chars of the prompt."""
    return f"Mock response from {model}: {prompt[:50]}"


def _default_mock_usage(prompt: str) -> dict[str, Any]:
    """The default deterministic usage: prompt length // 3 in, 10 out,
    in the canonical 5-key shape (via the shared ``empty_usage``
    helper's key set)."""
    usage = empty_usage()
    usage["input_tokens"] = len(prompt) // 3
    usage["output_tokens"] = 10
    return usage


def _default_chat_response(model: str, prompt: str) -> ChatResponse:
    """The default deterministic ChatResponse (the callable-returned-None
    fallback in both complete twins; value-identical to the response the
    HTTP path produces from :func:`_default_complete_body`)."""
    return ChatResponse(
        text=_default_mock_text(model, prompt),
        raw={}, model=model, provider="mock",
        usage=_default_mock_usage(prompt),
        finish_reason="stop", tool_calls=[],
    )


def _default_complete_body(model: str, prompt: str) -> dict[str, Any]:
    """The default deterministic wire body (the mock HTTP client's
    JSON form of the same construction)."""
    return {
        "_mock_default": True,
        "model": model,
        "text": _default_mock_text(model, prompt),
        "usage": _default_mock_usage(prompt),
        "finish_reason": "stop",
    }


# The default streaming pair's terminal-chunk usage (spec 104 shape;
# a constant so the sync/async twins share one home -- copied per chunk
# so consumers mutating a chunk's usage cannot leak into the constant).
_DEFAULT_STREAM_USAGE: dict[str, Any] = {
    "input_tokens": 5,
    "output_tokens": 3,
    "cached_input_tokens": None,
    "cache_creation_input_tokens": None,
    "reasoning_tokens": None,
}


def _default_stream_chunks(model: str) -> list[StreamChunk]:
    """The default 3-chunk canned sequence for complete_stream /
    acomplete_stream (one home; the twins previously built the same
    sequence twice)."""
    return [
        StreamChunk(text="Mock ", raw={}),
        StreamChunk(text="response ", raw={}),
        StreamChunk(
            text=f"from {model}.", raw={},
            finish_reason="stop",
            final=True,
            usage=dict(_DEFAULT_STREAM_USAGE),
        ),
    ]
