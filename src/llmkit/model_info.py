"""Canonical model metadata + JSON-backed lookup.

Provides a single source of truth for per-model metadata:
context window, capabilities, pricing, display name, tier, and
deprecation status. Each provider has a bundled JSON file at
``data/{provider}_models.json`` keyed by model id; the lookup is
JSON-only -- no HTTP requests. Provider-specific API fallback
for missing fields stays in the translate functions in
``llmkit.models``.

Every provider fact resolves through THE RESOLUTION LADDER
(:func:`llmkit.model_resolve.resolve`, spec 050): provider live API (when supported)
-> bundled exact -> consumer exact -> bundled family -> consumer
family -> honest ``None``. :meth:`ModelInfoLookup.lookup` stays
PURE (bundled JSON, exact-only); :func:`llmkit.model_resolve.resolve` is the composing
seam and stamps provenance (``ModelInfo.source``) on every result.

The era machinery (the ``ModelInfoLookup`` class, its load
policy, and the data-path confinement) lives in
``llmkit.model_catalog``; this module is the sealed public face
and the singleton doors. The generic boundary-safe matcher
(``longest_prefix_match``) lives at the ``model_info_parse``
leaf, beside the boundary rule it composes.

``__all__`` carries the module's public face. The seal keeps every
historically importable name byte-stable for the existing
importers (public faces re-exported from their source homes,
machinery re-exported from ``model_catalog``); the machinery is
explicitly importable, not star-exported.

Usage, through the door (one process-wide instance per provider)::

    from llmkit.model_info import get_lookup

    lookup = get_lookup("openai")
    info = lookup.lookup("gpt-5.6-sol")
    info.context_window     # -> 1048576
    info.capabilities        # -> {"completion": True, ...}
    info.pricing             # -> ModelPricing(input=5.00, output=25.00)
    lookup.lookup("unknown-model")  # -> None
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from llmkit.errors import LLMKitConfigurationError
from llmkit.model_catalog import (
    FAMILY_ROW,
    MODEL_ROW,
    ModelInfoLookup,
    _FLAG_NAMES as _FLAG_NAMES,
    _Loaded as _Loaded,
    _provider_declares_stub as _provider_declares_stub,
)
# The machinery re-exports keep the historically importable module
# face (tests read these names as model_info attributes); the tuple
# reference marks them used.
_MACHINERY_REEXPORTS = (
    _FLAG_NAMES,
    _Loaded,
    _provider_declares_stub,
)
from llmkit.model_info_parse import (
    CAPABILITY_FIELDS,
    SCHEMA_VERSION,
    SOURCE_BUNDLED_ROW,
    ModelInfo,
    ModelPricing,
    longest_prefix_match,
    private_info_copy,
)

# The tests' patch faces: a monkeypatch on
# ``llmkit.model_info.Path.read_text`` or on
# ``model_info.json.loads`` binds these names -- the pathlib.Path
# class object and the stdlib json module object, both shared with
# model_catalog, so a fake set through this namespace fires on the
# era loader's read+parse (import liveness, never copies).
_READ_PATCH_FACE = Path
_JSON_PATCH_FACE = json


# ---------------------------------------------------------------------------
# Canonical per-provider singleton
# ---------------------------------------------------------------------------
#
# ModelInfoLookup caching is per-instance: each construction is a fresh
# empty cache, so every new instance re-reads and re-parses the bundled
# JSON on first access.
# get_lookup() is the single canonical entry point: one instance per
# provider key for the life of the process, lock-guarded.
_lookups: dict[str, "ModelInfoLookup"] = {}
_lookups_lock = threading.Lock()


# A wire-provider key that reads a SIBLING provider's bundled catalog
# (the Responses wire is the OpenAI catalog; [spec 116]): the alias is
# applied at the ONE construction point so both keys share the one
# parsed instance -- the bundle is never copied, and the provider-side
# data-path validator stays fail-closed for every key it sees
# (a data-file symlink is refused there by design).
_DATA_KEY_ALIASES: dict[str, str] = {
    "openai-responses": "openai",
}


def _refuse_unknown_provider_key(provider: str, allow_unknown: bool) -> None:
    """The model-data door is registry-shaped (spec 107): an unknown
    STRING key refuses typed instead of reading as an empty catalog
    (a typo must be loud). Deliberately tolerated: a swapped provider
    whose ``provider_key`` is not a string (a test double riding
    provider routing) -- that shape was never a data-door caller and
    other layers type it; and ``allow_unknown`` (the ladder
    machinery's compose path, whose completion-never-fails law owns
    the silent-elsewhere face). The registry read is lazy and
    deferential: an unreadable registry (import cycles, bare test
    harnesses) reads as registered."""
    if allow_unknown or not isinstance(provider, str):
        return
    try:
        from llmkit.providers import _populate_registry, PROVIDER_REGISTRY
    except Exception:
        return
    try:
        if not PROVIDER_REGISTRY:
            _populate_registry()
    except Exception:
        return
    if provider in PROVIDER_REGISTRY:
        return
    raise LLMKitConfigurationError(
        f"unknown provider {provider!r}: no model-data door exists for "
        "it. Fix the provider key or register the provider.")


def get_lookup(
    provider: str, *, allow_unknown: bool = False,
) -> "ModelInfoLookup":
    """The process-wide ModelInfoLookup singleton for *provider*.

    One instance per provider key: the bundled JSON is read and parsed
    exactly once (per provider, per process) and shared by every
    consumer -- the capability ladder, billing-code checks, pricing
    aggregation, context-window lookups, prefix sets. Lock-guarded so
    concurrent first access builds exactly one instance. An
    unregistered provider key refuses typed
    (``LLMKitConfigurationError``): the door cannot conjure data for
    a key no registered provider claims (direct ``ModelInfoLookup``
    construction stays the test-double face). The ladder machinery
    and the cap engine pass ``allow_unknown=True``: their
    silent-elsewhere faces (the completion-never-fails fallback, the
    resolver's no-rows conversion, the fallthrough cap) own the
    tolerance.

    Aliased wire keys (``_DATA_KEY_ALIASES``) resolve to their bundle
    provider before the cache consult, so the alias target's instance
    is shared, never duplicated.
    """
    bundle_key = _DATA_KEY_ALIASES.get(provider, provider)
    _refuse_unknown_provider_key(provider, allow_unknown)
    lookup = _lookups.get(bundle_key)
    if lookup is not None:
        return lookup
    with _lookups_lock:
        lookup = _lookups.get(bundle_key)
        if lookup is None:
            # Module-global reference (not a from-import): monkeypatching
            # model_info.ModelInfoLookup affects construction, which the
            # singleton race pins rely on.
            lookup = ModelInfoLookup(bundle_key)
            _lookups[bundle_key] = lookup
    return lookup


def bundled_model_ids(provider: str) -> list[str]:
    """Sorted ids of the provider's bundled rows (the honest ID list for a
    provider with no live listing). Sanctioned bundle-level door."""
    return sorted({m.id for m in get_lookup(provider).iter_models()})


def bundled_model_row(provider: str, model_id: str) -> "ModelInfo | None":
    """The provider's bundled exact row for *model_id* (the sanctioned
    bundle-level door for a per-model fact read outside the ladder).

    Sanctioned for readers that must grade ONE model's capabilities
    from the bundle without the live ladder (the capability pre-flight's
    bundled-verification rung: a provider with no live listing API).
    Returns ``None`` when the bundle holds no row for the model --
    nothing to verify from.
    """
    return get_lookup(provider).lookup(model_id)


def bundled_prefix_matches(provider: str, prefix: str, model_id: str) -> bool:
    """Boundary-safe prefix match (ModelInfoLookup.prefix_matches) through the door."""
    return get_lookup(provider).prefix_matches(prefix, model_id)


def billing_vocabulary(provider: str) -> tuple[frozenset[str], tuple[str, ...]]:
    """The provider's billing (codes, phrases) vocabulary through the door."""
    lk = get_lookup(provider)
    return lk.billing_codes(), lk.billing_phrases()


def _reset_lookups() -> None:
    """Drop every cached lookup so the next ``get_lookup`` rebuilds it.

    Internal test-isolation hook for the module-level singleton
    state. Production code must not call this. Tests that
    monkeypatch a provider's bundled JSON reset the cache here
    (or via the instance's own ``reload()``) to avoid leaking
    state across tests.
    """
    with _lookups_lock:
        _lookups.clear()


__all__ = [
    "CAPABILITY_FIELDS",
    "SCHEMA_VERSION",
    "ModelInfo",
    "ModelInfoLookup",
    "ModelPricing",
    "get_lookup",
    "billing_vocabulary",
    "bundled_model_ids",
    "bundled_model_row",
    "bundled_prefix_matches",
    "FAMILY_ROW",
    "MODEL_ROW",
    "SOURCE_BUNDLED_ROW",
    "longest_prefix_match",
    "private_info_copy",
]
