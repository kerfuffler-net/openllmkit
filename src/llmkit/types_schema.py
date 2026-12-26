"""The format_schema face of the canonical types.

One home beside the canonical response/tool vocabulary
(``types.py``, which re-exports these names byte-stably):
ResponseSchema, and the serialize/copy/size-cap/canonicalize
family the three providers' request converters share.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

from llmkit.errors import LLMKitRequestError, LLMKitRequestTooLargeError
from llmkit.wire_validation import _non_string_keys


@dataclass
class ResponseSchema:
    """A typed JSON-schema constraint on a completion's output.

    Explicit and provider-portable -- the replacement for the
    old ``format_schema`` dict-with-magic-keys convention
    (``{"strict": True, "name": "..."}``).

    Args:
        name: schema name (used by OpenAI's strict JSON-schema
            mode and Anthropic's tool schemas).
        schema: the JSON Schema dict (a dict of
            ``{"type": "object", "properties": ...}`` shape).
        strict: when True, the provider uses its strictest
            enforcement mode (e.g. OpenAI's
            ``response_format={"type": "json_schema", ...}``).
            When False, falls back to a free-form JSON mode where
            supported (e.g. OpenAI's ``{"type": "json_object"}``).

    Provider-by-provider behaviour:

    - **OpenAI:** when ``strict=True``, sends
      ``response_format={"type": "json_schema", "json_schema": ...}``
      and **auto-injects** ``additionalProperties: false`` on
      every object in the schema (OpenAI's strict-mode
      requirement, otherwise 400). When ``strict=False``, sends
      the simple ``{"type": "json_object"}`` mode.
    - **Anthropic:** structured outputs are GA across the 4.5+ line
      (``output_config.format`` wire field, no beta header). When
      ``strict=True`` on a structured-output-capable model, sends the
      native ``output_config.format`` field (grammar-enforced; the
      schema is validated client-side against the documented support
      list first, then ``additionalProperties: false`` is injected).
      On a model the bundled data marks as unsupported, strict raises
      ``LLMKitConfigurationError``. When ``strict=False``, emits a
      best-effort system-prompt nudge; callers should still validate
      the output.
    - **Ollama:** maps ``strict=True`` to the schema dict (grammar-
      enforced structured output) and ``strict=False`` / a plain dict
      to Ollama's loose ``"json"`` free-form mode. On a Cloud model
      (the live ``model:cloud`` tag convention; the older ``-cloud``
      id suffix is a legacy fallback) ``format_schema`` is gated at
      the top of all four complete/stream variants: the gate reads
      per-model capability through the resolution ladder's live step /
      the bundled rows; the ``structured_output=True`` per-call
      override passes the gate. Ollama Cloud's historical failure
      mode is silent ignore (200 OK with non-JSON text).

    ``format_schema`` also accepts a plain ``dict`` -- the raw JSON
    Schema body itself, non-strict and unnamed. ``ResponseSchema``
    is the only path to strict enforcement or a provider-facing
    name. A dict passes through as-is: no magic-key extraction, so
    top-level ``strict``/``name`` keywords in a schema body are
    never silently stripped.
    """

    name: str
    schema: dict[str, Any]
    strict: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise LLMKitRequestError(
                "ResponseSchema.name is required (used by providers)"
            )
        if not isinstance(self.schema, dict):
            raise LLMKitRequestError(
                f"ResponseSchema.schema must be a dict, got {type(self.schema).__name__}"
            )
        # strict rides the wire as a provider's strict-mode switch;
        # a truthy non-bool ('yes', 1) would silently escalate
        # enforcement. Refuse typed before any wire read.
        if not isinstance(self.strict, bool):
            raise LLMKitRequestError(
                "ResponseSchema.strict must be a bool "
                f"(got {type(self.strict).__name__})"
            )


# Module-level cap (module scope, not redefined per-call).
_MAX_SCHEMA_BYTES = 1024 * 1024  # 1 MB


def _serialize_schema_for_cap(
    schema_body: dict[str, Any],
) -> str:
    """Serialize a schema body for the size-cap check, fail-loud on bad types.

    The cap check serializes the body once to measure its byte length.
    ``json.dumps(allow_nan=False)`` raises a raw ``TypeError`` for
    non-JSON-serializable objects (datetime, set, custom types) and a
    ``ValueError`` for non-finite floats (NaN/Infinity -- JSON has no
    such literals); either would escape the
    ``LLMKitError`` hierarchy and bypass caller error handling.
    Wrap it in ``LLMKitRequestError`` so every invalid-schema
    input raises a typed, catchable error.
    """
    # The wire dumps the body verbatim, so a non-string key would
    # ride the silent str() coercion and the payload would differ
    # from the caller's intent. The key walk is the wire gates' one
    # home (the Tool fields call it too); its own depth overflow
    # raises typed.
    if _non_string_keys(schema_body):
        raise LLMKitRequestError(
            "format_schema carries a non-string key: json.dumps "
            "would coerce it to the string spelling on the wire")
    try:
        return json.dumps(schema_body, allow_nan=False)
    except (TypeError, ValueError) as e:
        # Non-JSON-serializable objects or non-finite floats: the
        # caller's schema shape is wrong.
        raise LLMKitRequestError(
            f"format_schema is not JSON-serializable: {e}. The schema "
            f"body must contain only JSON-compatible values (str, int, "
            f"float, bool, None, list, dict)."
        ) from e
    except RecursionError as e:
        # Defence-in-depth: the string-key walk above refuses a
        # deeper-than-cap body typed, so this arm fires only if the
        # walk is ever removed or its cap raised past the
        # interpreter's limit.
        raise LLMKitRequestError(
            f"format_schema nests too deeply to serialize: {e}. "
            f"Reduce the schema's nesting depth."
        ) from e


def _copy_schema_body(schema_body: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy a VALIDATED schema body.

    Canonicalize hands the copy to the wire path, so provider
    injections (OpenAI strict mode auto-adds
    ``additionalProperties: false`` on every object) never leak into
    the caller's dict or ResponseSchema. Copying AFTER the typed
    validation faces keeps hostile bodies cheap to refuse; the copy's
    recursion arm is defence-in-depth (the string-key walk refuses a
    deeper-than-cap body before the copy), keeping the same typed
    door, never a raw escape. ``copy.deepcopy`` is the slow door (a serialized
    round-trip would copy at C speed); a validated body is small and
    the wire pays far more than this copy.
    """
    try:
        return copy.deepcopy(schema_body)
    except RecursionError as e:
        raise LLMKitRequestError(
            f"format_schema nests too deeply to copy: {e}. "
            f"Reduce the schema's nesting depth."
        ) from e


def _check_schema_cap(serialized: str) -> None:
    """Raise if the serialized schema exceeds the 1 MB hard cap.

    Shared by both canonicalize_format_schema branches (ResponseSchema
    and dict); one home for the cap check and its error text.
    """
    # The cap is a WIRE cap -- measure encoded
    # bytes (len(str) counts characters; astral-plane characters cost
    # up to 4 bytes each on the wire, so a char-count could pass a
    # payload the wire cap refuses).
    n_bytes = len(serialized.encode("utf-8"))
    if n_bytes > _MAX_SCHEMA_BYTES:
        raise LLMKitRequestTooLargeError(
            f"format_schema is {n_bytes} bytes; "
            f"hard cap is {_MAX_SCHEMA_BYTES} (1 MB). "
            f"Reduce the schema size and try again."
        )


def canonicalize_format_schema(
    format_schema: dict[str, Any] | ResponseSchema | None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Canonicalize a format_schema into (strict, name, schema_body).

    Shared by all 3 providers' _format_schema_* functions. Returns:
    - (False, "", None) if format_schema is None.
    - (strict, name, schema_body) for ResponseSchema or dict.

    Does NOT raise LLMKitNotSupportedError -- that's provider-specific.
    Each provider checks the strict flag and raises if it can't
    honor it.

    Enforces a 1 MB size cap on the serialized schema_body to
    prevent multi-MB schemas from ballooning the request JSON.
    Raises :class:`llmkit.errors.LLMKitRequestTooLargeError` if the cap
    is exceeded, or :class:`llmkit.errors.LLMKitRequestError` if the
    type is not ResponseSchema/dict/None (per-call
    input validation).
    The cap check serializes once; the caller re-serializes for the
    request, which is unavoidable -- the provider builds the full payload.
    """

    if format_schema is None:
        return False, "", None
    if isinstance(format_schema, ResponseSchema):
        # Validate FIRST (serialize the caller's body: the typed doors
        # fire on hostile shapes at no copy cost), then copy the
        # validated body. A copy before validation would pay its cost
        # twice on garbage -- and copy's own RecursionError would
        # escape the typed door raw.
        if format_schema.schema is not None:
            serialized = _serialize_schema_for_cap(format_schema.schema)
            _check_schema_cap(serialized)
            schema_body = _copy_schema_body(format_schema.schema)
        else:
            # The constructor's law accepts only a dict schema, so
            # this arm cannot fire; kept explicit-shape-free to stay
            # honest about the branch's absence.
            schema_body = None
        return format_schema.strict, format_schema.name, schema_body
    if isinstance(format_schema, dict):
        # A dict IS the raw schema body -- no magic-key extraction.
        # strict=False, name=""; the
        # full-control path is ResponseSchema. Top-level
        # "strict"/"name" keys pass through unmangled.
        # Defensive copy AFTER validation: providers mutate the body
        # on the wire (OpenAI strict mode injects
        # additionalProperties: false) -- the caller's dict never
        # absorbs a provider injection, and the cap/serializer read
        # the original (one serialization for validation; the wire
        # serializes the copy).
        serialized = _serialize_schema_for_cap(format_schema)
        _check_schema_cap(serialized)
        schema_body = _copy_schema_body(format_schema)
        return False, "", schema_body
    raise LLMKitRequestError(
        f"format_schema must be ResponseSchema, dict, or None, "
        f"got {type(format_schema).__name__}"
    )
