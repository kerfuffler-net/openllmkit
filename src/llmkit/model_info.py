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
    ModelInfo,
    ModelPricing,
    longest_prefix_match,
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


def get_lookup(provider: str) -> "ModelInfoLookup":
    """The process-wide ModelInfoLookup singleton for *provider*.

    One instance per provider key: the bundled JSON is read and parsed
    exactly once (per provider, per process) and shared by every
    consumer -- the capability ladder, billing-code checks, pricing
    aggregation, context-window lookups, prefix sets. Lock-guarded so
    concurrent first access builds exactly one instance.

    Aliased wire keys (``_DATA_KEY_ALIASES``) resolve to their bundle
    provider before the cache consult, so the alias target's instance
    is shared, never duplicated.
    """
    bundle_key = _DATA_KEY_ALIASES.get(provider, provider)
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
    "bundled_prefix_matches",
    "FAMILY_ROW",
    "MODEL_ROW",
    "longest_prefix_match",
]
