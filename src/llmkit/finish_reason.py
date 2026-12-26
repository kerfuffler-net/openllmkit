"""One finish_reason vocabulary across providers.

Normalized values: ``stop`` | ``length`` | ``tool_calls`` | ``content_filter``.
``None`` stays ``None`` (a truncated-stream marker has no finish reason). The
provider's native value stays available in ``raw``. UNKNOWN native values
raise ``LLMKitProviderError`` carrying the raw value machine-readable
(``raw_finish_reason``); a provider that shipped new vocabulary registers it
with :func:`register_native` (the tables' one runtime mutation door) or
edits the raw tables below (a release edit).

Gemini and Ollama report a plain ``stop`` even when the model called a tool,
so a response that carries tool calls normalizes to ``tool_calls`` there. An
UNKNOWN native value raises LLMKitProviderError (a valid-JSON wire payload
with a wrong shape -- no silent pass-through); a provider with no table at
all raises LLMKitConfigurationError (a setup face). A new provider reason is
a data edit in the tables below, made on purpose.
"""
from __future__ import annotations

import threading
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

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

# Caller-read-only views over the RAW homes (a MappingProxyType is a
# dynamic read-only view: a register_native edit of a raw home is
# visible through the sealed face; no caller can mutate through the
# view). The one mutation door is register_native below.
_tables: dict[str, MappingProxyType[str, str]] = {
    k: MappingProxyType(v) for k, v in _RAW_TABLES.items()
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
# Caller-read-only from this line on: the outer map is immutable and the
# per-provider views never hand out a mutable face; the raw homes mutate
# only through register_native.
_TABLES = MappingProxyType(_tables)

# The canonical vocabulary (spec 020): registrations and normalizers
# both key on it.
_VOCABULARY = frozenset({"stop", "length", "tool_calls", "content_filter"})

# Providers whose native "stop" does not distinguish a tool-call turn.
_STOP_HIDES_TOOLS = frozenset({"gemini", "ollama"})

# Serializes concurrent registrations: two registrars must not resize
# the same home dict under each other (readers ride views, never
# mutate).
_REGISTRATION_LOCK = threading.Lock()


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
        # Declared permanent: a wire-shape bug is deterministic, the
        # retry budget is never spent re-billing it.
        raise _MalformedFinishReasonError(
            provider,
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
        # rides the hierarchy; bare ValueError escaped it). The raw
        # value rides the exception machine-readable for diagnosis and
        # for a register_native recovery on the caller's side.
        raise _UnknownNativeReasonError(
            provider,
            f"unknown {provider} finish reason {raw!r}; register the "
            "vocabulary with llmkit.finish_reason.register_native or "
            "add it to llmkit/finish_reason.py (no silent pass-through)",
            raw_finish_reason=raw,
        )
    norm = table[raw]
    if norm == "stop" and has_tool_calls and provider in _STOP_HIDES_TOOLS:
        return "tool_calls"
    return norm


def tables() -> Mapping[str, Mapping[str, str]]:
    """The finish-reason tables, read-only: the per-provider native
    -> canonical spelling as an immutable shared face. For callers
    that derive a rule from the vocabulary (a blocked-reason set, a
    docs example) instead of normalizing one reason; the same frozen
    objects the normalizer reads, no copy."""
    return _TABLES


def reasons_mapping(provider: str, canonical: str) -> tuple[str, ...]:
    """The provider's raw finish reasons whose mapping IS
    ``canonical``, sorted, read under the registration lock: a racing
    register_native is the lock's other user, and a concurrent
    mutation never raises inside the read. For rule derivations
    riding the shared vocabulary -- an import-time snapshot of the
    table desyncs from registrations (the runtime recovery door), so
    a rule reader derives per use."""
    with _REGISTRATION_LOCK:
        return tuple(sorted(
            k for k, v in _RAW_TABLES.get(provider, {}).items()
            if v == canonical
        ))


class _MalformedFinishReasonError(LLMKitProviderError):
    """The malformed-native-reason raise (a non-string wire value
    where a finish reason belongs). A wire-shape bug is a contract
    face, not a transient one: the class declares itself so, and the
    classifier reads the declaration down the MRO before the family's
    status rules."""

    retryable = False

    def __init__(self, provider: str, message: str) -> None:
        super().__init__(provider, None, message)


def register_native(provider: str, raw: str, canonical: str) -> None:
    """Register a native finish reason the bundled tables don't carry.

    The runtime door for a provider that shipped new vocabulary ahead
    of a llmkit release: after the registration the pair normalizes
    exactly like a table-edited one (``tables()`` reflects it; aliased
    keys resolve to their home table, so ``vllm`` rides ``openai``'s
    registration). The registration is a deliberate act and mutates
    the home table (an aliased key mutates its home: one
    registration serves every key riding the same vocabulary).
    """
    if canonical not in _VOCABULARY:
        raise LLMKitConfigurationError(
            f"canonical finish reason {canonical!r} is not in the "
            "vocabulary (stop | length | tool_calls | content_filter)")
    if not isinstance(raw, str) or not raw:
        raise LLMKitConfigurationError(
            f"native finish reason must be a non-empty string, got "
            f"{raw!r}")
    if not isinstance(provider, str):
        raise LLMKitConfigurationError(
            f"provider must be a string, got {type(provider).__name__}")
    target = _tables.get(provider)
    # Aliased keys (vllm, openai-responses) resolve to their home's
    # raw table by object identity: one registration serves every key
    # riding the same vocabulary.
    home = next(
        (t for p, t in _RAW_TABLES.items() if _tables.get(p) is target),
        None,
    )
    if target is None or home is None:
        raise LLMKitConfigurationError(
            f"no finish_reason table for provider {provider!r}; add it "
            "to llmkit/finish_reason.py")
    with _REGISTRATION_LOCK:
        # The remap-refusal read holds the same lock the write does:
        # two racing registrars can never both pass the check (the
        # read-outside-lock shape raced the refusal).
        existing = home.get(raw)
        if existing is not None and existing != canonical:
            raise LLMKitConfigurationError(
                f"native finish reason {raw!r} already maps to "
                f"{existing!r}; refusing the remap")
        home[raw] = canonical


def _rebuild_unknown_reason(
    provider: str, message: str, raw_finish_reason: str,
) -> "_UnknownNativeReasonError":
    return _UnknownNativeReasonError(
        provider, message, raw_finish_reason=raw_finish_reason)


class _UnknownNativeReasonError(LLMKitProviderError):
    """The unknown-native-reason raise; carries the offending raw
    value machine-readable (``raw_finish_reason``). A vendor
    vocabulary change is a contract change, not a transient face:
    the class declares itself so, and the classifier reads the
    declaration down the MRO before the family's status rules."""

    retryable = False

    def __init__(
        self, provider: str, message: str, *, raw_finish_reason: str,
    ) -> None:
        self.raw_finish_reason = raw_finish_reason
        super().__init__(provider, None, message)

    def __reduce__(self) -> "tuple[Any, tuple[str, str, str]]":
        # The raw value rides reconstruction: the machine-readable
        # contract survives copy and pickle.
        return (
            _rebuild_unknown_reason,
            (self.provider, self.message, self.raw_finish_reason),
        )


__all__ = ["known_provider", "normalize_finish_reason", "register_native", "tables"]
