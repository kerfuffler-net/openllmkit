"""One finish_reason vocabulary across providers.

Normalized values: ``stop`` | ``length`` | ``tool_calls`` | ``content_filter``.
``None`` stays ``None`` (a truncated-stream marker has no finish reason). The
provider's native value stays available in ``raw``.

Gemini and Ollama report a plain ``stop`` even when the model called a tool,
so a response that carries tool calls normalizes to ``tool_calls`` there. An
UNKNOWN native value raises LLMKitProviderError (a valid-JSON wire payload
with a wrong shape -- no silent pass-through); a provider with no table at
all raises LLMKitConfigurationError (a setup face). A new provider reason is
a data edit in the tables below, made on purpose.
"""
from __future__ import annotations

from types import MappingProxyType

from llmkit.errors import LLMKitConfigurationError, LLMKitProviderError

_RAW_TABLES: dict[str, dict[str, str]] = {
    "anthropic": {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "pause_turn": "stop",
        "max_tokens": "length",
        "model_context_window_exceeded": "length",
        "tool_use": "tool_calls",
        "refusal": "content_filter",
    },
    "openai": {
        "stop": "stop",
        "length": "length",
        "tool_calls": "tool_calls",
        "function_call": "tool_calls",
        "content_filter": "content_filter",
    },

    "gemini": {
        "STOP": "stop",
        "FINISH_REASON_UNSPECIFIED": "stop",
        "OTHER": "stop",
        "MAX_TOKENS": "length",
        "SAFETY": "content_filter",
        "RECITATION": "content_filter",
        "LANGUAGE": "content_filter",
        "BLOCKLIST": "content_filter",
        "PROHIBITED_CONTENT": "content_filter",
        "SPII": "content_filter",
        "IMAGE_SAFETY": "content_filter",
        "MALFORMED_FUNCTION_CALL": "tool_calls",
    },
    "ollama": {
        "stop": "stop",
        "length": "length",
        "load": "stop",
        "unload": "stop",
    },
}

# Read-only tables: a mutation of one provider's table can never silently
# rewrite another's (MappingProxyType views; a vocabulary edit happens in
# the raw literal above). The public face is _TABLES.
_tables: dict[str, MappingProxyType[str, str]] = {
    k: MappingProxyType(dict(v)) for k, v in _RAW_TABLES.items()
}
# vLLM serves the OpenAI-compatible wire and emits OpenAI-native
# finish reasons verbatim (spec 112): the table IS openai's, aliased
# at construction, so a new openai vocabulary face can never lag in a
# parallel copy.
_tables["vllm"] = _tables["openai"]
# The Responses wire serves the same OpenAI-native finish reasons
# verbatim (the tool-call finish carries the same vocabulary): the
# table IS openai's, aliased at construction like vllm's above.
_tables["openai-responses"] = _tables["openai"]
# Sealed from this line on: per-provider views are MappingProxyTypes
# and the outer map joins them immutably.
_TABLES = MappingProxyType(_tables)

# Providers whose native "stop" does not distinguish a tool-call turn.
_STOP_HIDES_TOOLS = frozenset({"gemini", "ollama"})


def known_provider(name: str) -> bool:
    """True when *name* carries a finish-reason table: the shared
    response parser hands its own key only when the table exists,
    else the openai-shaped default reads (a mock-shaped wire payload
    in tests rides the default)."""
    return name in _TABLES


def normalize_finish_reason(
    provider: str, raw: str | None, has_tool_calls: bool = False,
) -> str | None:
    """Map a provider-native finish reason to the canonical vocabulary."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        # A wire bug (an int code, a dict) is a provider-error face
        # before the table read: the membership test on a non-string
        # would fall through as a silent miss instead of refusing.
        raise LLMKitProviderError(
            provider, None,
            f"{provider} finish reason must be a string, got "
            f"{type(raw).__name__}")
    table = _TABLES.get(provider)
    if table is None:
        raise LLMKitConfigurationError(
            f"no finish_reason table for provider {provider!r}; add it "
            "to llmkit/finish_reason.py (a setup face)")
    if raw not in table:
        # A valid-JSON wire payload whose stop vocabulary does not
        # parse -- the typed provider-error face (retry classification
        # rides the hierarchy; bare ValueError escaped it).
        raise LLMKitProviderError(
            provider, None,
            f"unknown {provider} finish reason {raw!r}; add it to "
            "llmkit/finish_reason.py (no silent pass-through)")
    norm = table[raw]
    if norm == "stop" and has_tool_calls and provider in _STOP_HIDES_TOOLS:
        return "tool_calls"
    return norm


__all__ = ["known_provider", "normalize_finish_reason"]
