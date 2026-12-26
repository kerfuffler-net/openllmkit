"""The wire-validation gates: string-key walks and JSON-serializability.

One leaf importing only the typed errors the gates raise: the
shared vocabulary (llmkit.types) and the messages boundary import
their payload-shape gates here, so the one-home rule costs no
shared-vocabulary -> domain-module private import.
"""

from __future__ import annotations

import json
from typing import Any

from llmkit.errors import LLMKitRequestError

__all__ = ["_json_payload_raises", "_non_string_keys"]

_KEYS_WALK_MAX_DEPTH = 100


def _non_string_keys(obj: Any, _depth: int = 0) -> bool:
    """True when any dict in *obj* -- at any nesting depth -- carries
    a non-string key: json.dumps silently coerces nested keys to the
    string spelling on the wire and serializes tuples as arrays, so
    a top-level-only dict/list walk would let the wire payload
    differ from the caller's intent.

    Depth-bounded: a payload nested deeper than ``_KEYS_WALK_MAX_DEPTH``
    -- including a self-referential chain -- raises
    :class:`LLMKitRequestError` at the gate instead of surfacing bare
    RecursionError from the walk itself."""
    if _depth > _KEYS_WALK_MAX_DEPTH:
        raise LLMKitRequestError(
            "nested payload exceeds the string-key walk depth "
            f"({_KEYS_WALK_MAX_DEPTH}); it may be cyclic or "
            "pathologically deep"
        )
    if isinstance(obj, dict):
        if any(not isinstance(k, str) for k in obj):
            return True
        return any(_non_string_keys(v, _depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_non_string_keys(v, _depth + 1) for v in obj)
    return False


def _json_payload_raises(obj: Any, message: str) -> None:
    """Refuse a payload that cannot ride ``json.dumps`` -- a
    non-serializable leaf or, on pathologically deep (cyclic)
    nesting, an uncaught ``RecursionError`` -- as the caller's typed
    error. The one home for the boundary gate: the wire dumps tool
    parameters, tool-use input, and provider_data verbatim, so an
    unserializable leaf must fail here, not inside a provider's
    builder. The except pair catches unserializable leaves and
    NaN/Infinity (``allow_nan=False``); the ``RecursionError`` arm is
    defence-in-depth -- every caller here runs the depth walk first,
    so the arm fires only for a future caller that reaches this gate
    unwalked (json.dumps would otherwise escape untyped)."""
    try:
        json.dumps(obj, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as e:
        raise LLMKitRequestError(f"{message} ({e})") from e
