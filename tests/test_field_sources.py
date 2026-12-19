"""Step C2: per-field provenance (ModelInfo.field_sources), spec 050."""

from __future__ import annotations

from llmkit.model_info import ModelInfo, get_lookup
from llmkit.model_resolve import compose


def _bundled_id() -> str:
    lk = get_lookup("openai")
    return next(m.id for m in lk.iter_models()
                if m.context_window is not None and (m.raw or {}).get("capabilities") is not None)


def test_default_is_empty_and_serialised():
    info = ModelInfo(id="x", provider="p")
    assert info.field_sources == {}
    assert info.to_dict()["field_sources"] == {}


def test_to_dict_carries_the_capability_verdict_fields():
    # The serialization face is deliberate: the promoted verdict
    # fields ride to_dict alongside the canonical shape.
    info = ModelInfo(id="x", provider="p", api_caps={"vision": True},
                     api_caps_exhaustive=True)
    d = info.to_dict()
    assert d["api_caps"] == {"vision": True}
    assert d["api_caps_exhaustive"] is True


def test_composed_raw_strips_legacy_verdict_keys():
    # Defense in depth: a legacy row still carrying the raw-key
    # convention composes clean -- the verdict keys are popped from
    # the merged raw and the field verdict overlays the ladder.
    live = ModelInfo(id="zzz-fs-c2", provider="openai",
                     api_caps={"vision": True}, api_caps_exhaustive=False,
                     raw={"api_caps": {"thinking": True},
                          "exhaustive": True})
    row = compose("openai", "zzz-fs-c2", live)
    assert "api_caps" not in row.raw
    assert "exhaustive" not in row.raw
    assert row.capabilities["vision"] is True


def test_live_id_only_row_names_bundle_as_context_source():
    mid = _bundled_id()
    live = ModelInfo(id=mid, provider="openai",
                     api_caps={}, api_caps_exhaustive=False)
    row = compose("openai", mid, live)
    assert row.source == "live"  # headline: top contributing rung, unchanged
    assert row.field_sources["context_window"] == "bundled-exact"
    assert row.field_sources["capabilities"] == "bundled-exact"
    assert "api_caps_overlay" not in row.field_sources


def test_live_declared_field_is_live():
    mid = _bundled_id()
    live = ModelInfo(id=mid, provider="openai", context_window=123,
                     api_caps={"vision": True}, api_caps_exhaustive=False)
    row = compose("openai", mid, live)
    assert row.context_window == 123
    assert row.field_sources["context_window"] == "live"
    assert row.field_sources["api_caps_overlay"] == "live"


def test_exhaustive_live_set_names_live_for_capabilities():
    mid = _bundled_id()
    live = ModelInfo(id=mid, provider="openai",
                     api_caps={"completion": True}, api_caps_exhaustive=True)
    row = compose("openai", mid, live)
    assert row.field_sources["capabilities"] == "live"


def test_tagged_id_borrowing_is_family_grade():
    lk = get_lookup("ollama")
    base = next(iter(lk._ensure_loaded().cache))
    row = compose("ollama", f"{base}:zz-tag")
    assert row.source == "bundled-family"
    assert set(row.field_sources.values()) <= {"bundled-family", "bundled-defaults", "merged", "default"}


def test_only_declared_fields_appear():
    live = ModelInfo(id="zzz-unknown-c2", provider="openai",
                     api_caps={}, api_caps_exhaustive=False)
    row = compose("openai", "zzz-unknown-c2", live)
    assert row.field_sources.get("context_window") is None
    assert row.field_sources["capabilities"] == "bundled-defaults"


def test_deprecated_or_merge_notes_merged_face():
    # The OR merge is its own provenance face (deprecated is excluded
    # from the scalar loop): the entry names the face, not a rung.
    mid = _bundled_id()
    live = ModelInfo(id=mid, provider="openai", deprecated=True,
                     api_caps={})
    row = compose("openai", mid, live)
    assert row.deprecated is True
    assert row.field_sources["deprecated"] == "merged"


def test_defaulted_display_name_notes_default_face():
    # No rung declared a display name: the request's own id becomes
    # it, and the provenance names that face -- a provenance audit
    # never reads the defaulted field as unset.
    mid = "zzz-unknown-no-row-name"
    live = ModelInfo(id=mid, provider="openai",
                     api_caps={})
    row = compose("openai", mid, live)
    assert row.display_name == mid
    assert row.field_sources["display_name"] == "default"


def test_declared_display_name_keeps_no_default_stamp():
    # A rung declared the display name: the scalar loop stamps it
    # itself and the default face never fires.
    mid = _bundled_id()
    live = ModelInfo(id=mid, provider="openai",
                     display_name="Declared Name",
                     api_caps={})
    row = compose("openai", mid, live)
    assert row.display_name == "Declared Name"
    # The scalar loop stamped it with the declaring rung; the default
    # face never fired.
    assert row.field_sources["display_name"] == "live"


def test_defaults_rung_value_reads_the_named_constant():
    # The bundled-defaults value has one home now. The defaults face
    # is reached only when no rung declares a capability block -- an
    # unknown id with an empty live overlay, never a bundled row
    # (whose block stops the cascade at bundled-exact).
    from llmkit.model_resolve import SOURCE_BUNDLED_DEFAULTS

    live = ModelInfo(id="zzz-unknown-no-caps", provider="openai",
                     api_caps={})
    row = compose("openai", "zzz-unknown-no-caps", live)
    assert row.field_sources["capabilities"] == SOURCE_BUNDLED_DEFAULTS
    assert SOURCE_BUNDLED_DEFAULTS == "bundled-defaults"


def test_deprecated_or_merge_stamps_merged_unconditionally():
    # The spec's "always reads merged": even an all-False OR stamps
    # the merge face -- the OR decision itself is the provenance.
    mid = _bundled_id()
    live = ModelInfo(id=mid, provider="openai", deprecated=False,
                     api_caps={})
    row = compose("openai", mid, live)
    assert row.deprecated is False
    assert row.field_sources["deprecated"] == "merged"
