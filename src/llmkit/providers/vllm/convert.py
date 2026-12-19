"""vLLM payload/response conversion (spec 112).

The wire is the OpenAI chat-completions wire -- the provider-neutral
helpers (message translation, tool shapes, sampling allowlists, usage
extraction) are imported from the openai convert module, never
copied. This module owns only what differs for the vLLM server:

- provider-key-aware data lookups (``vllm_models.json`` /
  the vllm bundle reasoning block) for output caps, the
  reasoning-prefix routing, and normalized reasoning resolution;
- the include_reasoning guard: the vllm wire CAN return reasoning
  text (server booted ``--reasoning-parser``), so acceptance is
  per-model data (``reasoning_text: true`` on the bundled row),
  fail-closed loud without it;
- the reasoning field's extraction on the sync response -- either
  spelling (the engine parser emits ``reasoning``; deepseek-style
  parsers emit ``reasoning_content``), gated on the same
  ``reasoning_text`` declaration as the guard (the stream twin lives
  in ``sse.py``; both shipped and amended together per the spec-110
  twin-drift rule).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llmkit.model_info_parse import ModelInfo

from typing import Any

from llmkit.errors import LLMKitNotSupportedError
from llmkit.types import ChatResponse
from llmkit.providers.openai.convert import _openai_response_to_chat
from llmkit.providers.openai.profile import VLLM_PROFILE


def _reasoning_declared(model: str, info: "ModelInfo | None" = None) -> bool:
    """Whether *model*'s bundled row declares ``reasoning_text: true``.

    The single home for the declaration read: the request-path guard,
    the sync extraction, and the provider's stream calls all resolve
    the same row field through this helper (fail-closed -- unknown
    model or absent field is False, so no path can surface reasoning
    text for an undeclared model). The consult matches the compose
    ladder: the id as served first (the ``vllm/`` route prefix is
    stripped), the lowercased form as the fallback -- model keys
    carry the served spelling verbatim.
    """
    lower = model.lower()
    served = model[len("vllm/"):] if lower.startswith("vllm/") else model
    if info is None:
        from llmkit.model_resolve import resolve
        info = resolve("vllm", served)
        if info is None and served != lower:
            info = resolve("vllm", lower)
    return bool(info is not None and (info.raw or {}).get("reasoning_text"))


def _check_include_reasoning(model: str, include_reasoning: bool | None) -> None:
    """The per-model include_reasoning guard (spec 112).

    The vllm wire CAN return reasoning text (when the server is
    booted ``--reasoning-parser``), so -- unlike the openai
    provider's unconditional refusal -- acceptance is declared
    per-model by the bundled row's ``reasoning_text`` field.
    Fail-closed: no row or no field refuses loud, naming both the
    row field and the server boot flag. ``None`` and ``False``
    pass the guard (the extraction path gates them against the
    same declaration; the strip law handles False post-response).
    """
    if include_reasoning is not True:
        return
    if not _reasoning_declared(model):
        raise LLMKitNotSupportedError(
            provider="vllm",
            capability="include_reasoning",
            hint=(
                f"model {model!r} does not declare reasoning_text: true "
                "in vllm_models.json, or the model is unknown to the "
                "bundle; reasoning text also requires the server booted "
                "--reasoning-parser (spec 112)"
            ),
        )


def _vllm_response_to_chat(
    provider_key: str, model: str, data: dict[str, Any]
) -> ChatResponse:
    """Convert a vLLM chat-completions payload to a ``ChatResponse``.

    The base translation is the openai parser's (the wire shape is
    identical, tool_calls and all); this wrapper overlays the
    reasoning field -- present only when the server was booted
    ``--reasoning-parser`` and the model deliberated. Extraction is
    fail-closed the same way the request guard is: the row's
    ``reasoning_text`` declaration gates it (one home,
    ``_reasoning_declared``), so an undeclared or unknown model
    never surfaces reasoning text regardless of what the server
    sent. Absent field or undeclared model -> honest None.
    """
    resp = _openai_response_to_chat(provider_key, model, data)
    if not _reasoning_declared(model):
        return resp
    choices = data.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        # vLLM's reasoning field name is SERVER-PARSER-DEPENDENT:
        # the engine parser emits ``reasoning`` on both the message
        # and the stream delta; deepseek-style parsers emit the
        # doc-standard ``reasoning_content``. Two spellings of one
        # mechanism, one home, precedence documented: the engine
        # field first, the doc-standard second. Absent both ->
        # honest None.
        reasoning = next(
            (message[f] for f in VLLM_PROFILE.reasoning_fields if message.get(f)), None
        )
        if reasoning:
            resp.reasoning = reasoning
    return resp