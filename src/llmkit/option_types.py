"""Option-type validation at the adapter seam.

The gap this closes: config-file readers hand options
to llmkit as strings by construction (INI values are strings;
``max_tokens: "8192"``), Ollama silently tolerated it, and
Anthropic's strict API 400'd from the server with a raw error.
That exposed llmkit's gap: provider adapters own option
TYPES -- one calling convention across providers. The type
knowledge is provider-specific in general, but the KNOWN NUMERIC
KNOBS are shared vocabulary across all four adapters, and a
string (or bool, or list) where a number is declared is a caller
bug in every dialect.

Fail LOUD at the adapter, with a fix-it message, instead of a
raw 400 from the server with a request id. Ollama raises
uniformly too -- silent tolerance is the same seam bug wearing
a friendlier mask; a provider that would accept the malformed
value hides the caller's bug until a strict provider reads it
(the original hiding place).

Deliberately NOT done here: no coercion. "8192" -> 8192 repair
would hide the caller's bug (the no-silent-coercions doctrine);
the error names the exact key and the exact fix.
"""

from __future__ import annotations

import math
from typing import Any

from llmkit.errors import LLMKitRequestError

__all__ = ["validate_option_types", "NUMERIC_OPTION_KEYS"]


# The known numeric knobs, with the declared type used in error
# messages. Enforcement is by numeric KIND (int or float, never
# bool): ``temperature=1`` is as valid as ``temperature=1.0``,
# so int values are accepted for float-declared keys -- the bug
# class this catches is non-numbers (strings from config files,
# bools, lists), not numeric-subtype pedantry.
NUMERIC_OPTION_KEYS: dict[str, str] = {
    # Cross-provider sampling / limits
    "temperature": "float",
    "top_p": "float",
    "top_k": "int",
    "max_tokens": "int",
    "max_completion_tokens": "int",
    "seed": "int",
    # Ollama generation options
    "num_predict": "int",
    "num_ctx": "int",
    "repeat_penalty": "float",
    "min_p": "float",
    "mirostat": "int",
    "mirostat_eta": "float",
    "mirostat_tau": "float",
    # OpenAI passthrough penalties
    "presence_penalty": "float",
    "frequency_penalty": "float",
}


def validate_option_types(
    provider_key: str,
    options: dict[str, Any] | None,
) -> None:
    """Fail loud when a known numeric option carries a non-number.

    Called by every adapter's payload builder (the single choke
    point shared by all four call paths: complete, complete_stream,
    acomplete, acomplete_stream) BEFORE the options merge into
    the wire payload. Raises
    :class:`~llmkit.errors.LLMKitRequestError` naming the
    key, the declared type, the actual type, and the fix; never
    coerces (a coerced value hides the caller's bug until a
    strict provider rejects something subtler).

    Unknown keys are NOT this function's business: each adapter
    already fail-louds unknown options in its own vocabulary
    (OpenAI/Gemini allowlists, Anthropic passthrough, Ollama
    passthrough) -- this check is only the shared numeric set.
    """
    if options is not None and not isinstance(options, dict):
        raise LLMKitRequestError(
            f"{provider_key}: options must be a dict or None, "
            f"got {type(options).__name__}"
        )
    if options and "timeout" in options:
        raise LLMKitRequestError(
            f"{provider_key}: options['timeout'] is not supported (a per-call timeout would be "
            "silently ignored). Set the timeout on the client or provider instead, e.g. "
            "the provider's timeout / stream_timeout constructor arguments."
        )
    for key, value in (options or {}).items():
        declared = NUMERIC_OPTION_KEYS.get(key)
        if declared is None:
            continue
        # bool is an int subclass in Python -- reject it explicitly;
        # ``temperature=true`` is a config-file dialect, not a number.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise LLMKitRequestError(
                f"{provider_key}: options[{key!r}]: expected "
                f"{declared}, got {type(value).__name__} -- pass "
                f"numeric values, not strings (config-file readers: "
                f"coerce before calling, e.g. "
                f"{key}=int(value) or float(value))"
            )
        # The table's own comment promises int-for-float acceptance
        # ONLY: a float where an int is declared (top_k=1.5) is the
        # same caller bug class, refused at the same seam.
        if declared == "int" and isinstance(value, float):
            raise LLMKitRequestError(
                f"{provider_key}: options[{key!r}]: expected "
                f"{declared} (an integer), got float {value!r} -- "
                f"pass an integer for int-declared keys"
            )
        if not math.isfinite(value):
            raise LLMKitRequestError(
                f"{provider_key}: options[{key!r}]: must be a finite "
                f"number (got {value!r}); NaN/Inf are not valid knob "
                f"values"
            )
