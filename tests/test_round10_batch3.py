"""Batch 3 (metadata fail-loud + immutability) -- pins.

Every lead was verified against the tree before pinning. Real and fixed:

- H8: ModelInfoLookup.lookup()/iter_models() handed out the SHARED cached
  ModelInfo objects (family_lookup already copies; the exact path did not).
- H13: the claude-mythos-5 / claude-mythos-5-1 rows carry no
  max_output_tokens although both _notes document a 128K output limit.
- M34: list_models' own error hint promised "model IDs without metadata"
  when list_models_full is unsupported; it raised instead of serving the
  bundled catalog.
- M35: ModelCatalog.get_cached_models() exposed the internal list,
  set_cached_models documented a lock invariant the object could not
  enforce, and the catalog called the provider's private
  _infer_capabilities (renamed public by M35; DELETED by H10
  -- the catalog now delegates to the one mechanism in
  llmkit.model_resolve).
- M25: context_window accepted zero/negative, display_name accepted
  non-strings, and pricing rates accepted negative and non-finite values.
- M53 prefix cache survives a lookup reset -- DISMISSED: the
  pattern-3 design record pins the convert module to NO local
  lookup instance and a cache-for-life confirmed frozenset; the
  split-brain is real only for tests that mutate the bundled JSON,
  and the recorded cure is the documented reset pairing helper.
  Production never reloads bundled JSON mid-process.
- M27: TokenEstimate documented a "family" confidence tier that cannot
  occur (no family rows in token_families.json, no family path in the
  resolver), and empty text reported "model" though no row was applied.

Dismissed with evidence (see the plan doc): M28 (a facet of H8, covered by
the lookup-boundary copy), M31 (the model_info re-export IS the deliberate
public API, pinned by consumers), M32 (clear-to-repopulate is the
registry's test-pinned reset mechanism; docstring honesty only), M33 (the
broad import-time capture is a documented resilient design; the stub
carries the cause and LLMKIT_EAGER_PROVIDERS exists for early detection).

H9: the warn-and-degrade load behavior is pinned across rounds 7-8 and
pattern-3 (warn-once, load_succeeded(), thread-safe degrade) -- a fail-loud
loader would reverse ratified pins and is HELD for an operator ruling. Only the module
docstring's overstatement ("fails loud") is corrected here.
"""

from __future__ import annotations

import json

import pytest

from llmkit.model_info import ModelInfoLookup
from llmkit.density import estimate_tokens
from llmkit.errors import LLMKitNotSupportedError
from llmkit.model_info_parse import SCHEMA_VERSION
from llmkit.model_read import _parse_model_entry
from llmkit.provider import LLMProvider


# --- H8: the exact path hands out private copies ---------------------------

def _first_id(lk: ModelInfoLookup) -> str:
    m = next(iter(lk.iter_models()))
    assert m.id
    return m.id


def test_lookup_returns_a_private_copy() -> None:
    lk = ModelInfoLookup("openai")
    mid = _first_id(lk)
    a = lk.lookup(mid)
    assert a is not None
    saved = a.capabilities.get("completion")
    a.capabilities["completion"] = not saved
    a.raw["context_window"] = 1
    b = lk.lookup(mid)
    assert b is not None
    assert b is not a
    assert b.capabilities.get("completion") == saved
    assert b.raw.get("context_window") != 1


def test_iter_models_yields_private_copies() -> None:
    lk = ModelInfoLookup("openai")
    first = next(iter(lk.iter_models()))
    mid = first.id
    saved = dict(first.capabilities)
    first.capabilities["completion"] = not first.capabilities.get("completion", False)
    again = next(iter(lk.iter_models()))
    assert again.id == mid
    assert again.capabilities.get("completion") == saved.get("completion")


# --- bundle detail rows carry their documented output caps -----------------

def test_bundle_rows_carry_their_documented_output_cap() -> None:
    lk = ModelInfoLookup("anthropic")
    for mid, cap in (("claude-sonnet-5-5", 128000), ("claude-haiku-5-5", 128000)):
        info = lk.lookup(mid)
        assert info is not None, mid
        # Both _notes document a 128K output limit.
        assert info.max_output_tokens == cap, mid


# --- M34: no live listing -> the bundled catalog serves the IDs ------------

class _NoListing:
    provider_key = "onnx"

    def list_models_full(self) -> list:
        raise LLMKitNotSupportedError(
            provider="onnx", capability="list_models_full"
        )


def test_list_models_falls_back_to_the_bundled_catalog() -> None:
    from llmkit.model_info import bundled_model_ids
    from llmkit.provider import LLMProvider

    ids = LLMProvider.list_models(_NoListing())  # type: ignore[arg-type]
    bundled = sorted({m.id for m in ModelInfoLookup("onnx").iter_models()})
    assert ids and ids == bundled == bundled_model_ids("onnx")


# --- M35: catalog cache hygiene + the public hook ---------------------------

def test_get_cached_models_returns_a_copy() -> None:
    import threading

    from llmkit.provider import LLMProvider

    cat = _NoListing()
    cat._models_full_cache = None  # type: ignore[attr-defined]
    cat._cache_lock = threading.Lock()  # type: ignore[attr-defined]
    stored = [1, 2]
    LLMProvider._set_cached_models(cat, stored)  # type: ignore[arg-type]
    got = LLMProvider._get_cached_models(cat)  # type: ignore[arg-type]
    assert got == stored
    got.append(3)  # type: ignore[arg-type]
    assert LLMProvider._get_cached_models(cat) == stored  # type: ignore[arg-type]


def test_capability_hook_is_deleted() -> None:
    # H10: zero implementers; the
    # ladder plus data is the whole story. Both spellings gone.
    assert not hasattr(LLMProvider, "infer_capabilities")
    assert not hasattr(LLMProvider, "_infer_capabilities")


# --- M25: parser invariants (direct unit pins) -----------------------------

def _entry(**over: object) -> dict:
    base: dict = {"context_window": 8192}
    base.update(over)
    return base


def test_context_window_must_be_positive() -> None:
    with pytest.raises(ValueError, match="context_window"):
        _parse_model_entry("openai", "m", _entry(context_window=0))
    with pytest.raises(ValueError, match="context_window"):
        _parse_model_entry("openai", "m", _entry(context_window=-5))


def test_display_name_must_be_a_string() -> None:
    with pytest.raises(ValueError, match="display_name"):
        _parse_model_entry("openai", "m", _entry(display_name=123))


def test_pricing_rates_must_be_nonnegative_and_finite() -> None:
    with pytest.raises(ValueError, match="input_per_million"):
        _parse_model_entry("openai", "m", _entry(
            pricing={"input_per_million": -1.0, "output_per_million": 2.0}))
    with pytest.raises(ValueError, match="output_per_million"):
        _parse_model_entry("openai", "m", _entry(
            pricing={"input_per_million": 1.0, "output_per_million": float("nan")}))
    with pytest.raises(ValueError, match="output_per_million"):
        _parse_model_entry("openai", "m", _entry(
            pricing={"input_per_million": 1.0, "output_per_million": float("inf")}))


# --- M53: the prefix cache tracks the lookup singleton ----------------------

def _openai_payload(prefixes: list) -> str:
    return json.dumps({
        "schema_version": SCHEMA_VERSION,
        "provider": "openai",
        "defaults": {},
        "models": {},
        "prefixes": {"reasoning": prefixes},
    })
# --- M27: empty text reports the honest confidence tier --------------------

def test_empty_text_reports_universal_confidence() -> None:
    est = estimate_tokens("")
    assert est.tokens == 0
    assert est.confidence == "universal"