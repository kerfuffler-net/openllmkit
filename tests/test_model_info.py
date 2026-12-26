"""Tests for ModelInfoLookup -- thread safety, validation, retry, reload, schema.

The ModelInfoLookup class inherits the same load/cache/retry/reload
design as the previous ContextWindowLookup (the behavior contract is
kept), so the equivalent tests carry over. Coverage also includes the
schema features: schema_version guard, capabilities
dict parsing, pricing parsing, type validation.
"""

from __future__ import annotations
import copy
import json
import threading

import pytest

from llmkit.errors import LLMKitConfigurationError


from llmkit.model_info import (
    CAPABILITY_FIELDS,
    SCHEMA_VERSION,
    ModelInfo,
    ModelInfoLookup,
    ModelPricing,
    _reset_lookups,
)
from llmkit.model_resolve import ConsumerModelData, resolve


def _valid_data(
    models: dict,
    *,
    provider: str = "openai",
    version: int = SCHEMA_VERSION,
    defaults: dict[str, bool] | None = None,
    families: list[dict] | None = None,
    error_taxonomy: dict | None = None,
) -> str:
    """Build a valid schema-2 JSON string for monkey-patching read_text.

    Schema 2 requires a ``defaults`` block; the fixture supplies an
    empty one by default so existing schema-1-shaped tests keep
    working without thinking about the trust fallback.
    """
    payload: dict = {
        "schema_version": version,
        "provider": provider,
        "models": models,
        "defaults": {} if defaults is None else defaults,
    }
    if families is not None:
        payload["families"] = families
    if error_taxonomy is not None:
        payload["error_taxonomy"] = error_taxonomy
    return json.dumps(payload)


class TestEnsureLoaded:
    """Tests for _ensure_loaded -- load, cache, validate, retry."""

    def test_loads_on_first_lookup(self, monkeypatch):
        """First lookup triggers file load."""
        data = {
            "gpt-4": {"context_window": 128000},
            "gpt-5": {"context_window": 200000},
        }
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(data),
        )
        lookup = ModelInfoLookup("openai")
        assert lookup.lookup("gpt-4").context_window == 128000
        assert lookup.lookup("gpt-5").context_window == 200000

    def test_caches_after_first_load(self, monkeypatch):
        """Second lookup uses cache -- read_text called once."""
        call_count = 0

        def fake_read(self, encoding="utf-8"):
            nonlocal call_count
            call_count += 1
            return _valid_data({"gpt-4": {"context_window": 128000}})

        monkeypatch.setattr("llmkit.model_info.Path.read_text", fake_read)
        lookup = ModelInfoLookup("openai")
        lookup.lookup("gpt-4")
        lookup.lookup("gpt-4")
        assert call_count == 1

    def test_concurrent_load(self, monkeypatch):
        """Two threads calling lookup simultaneously -- both get same ModelInfo."""
        data = {
            "gpt-4": {"context_window": 128000},
            "claude-3": {"context_window": 200000},
        }

        def fake_read(self, encoding="utf-8"):
            return _valid_data(data)

        monkeypatch.setattr("llmkit.model_info.Path.read_text", fake_read)
        lookup = ModelInfoLookup("openai")
        results: list[int] = []

        def worker():
            info = lookup.lookup("gpt-4")
            results.append(info.context_window if info else -1)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert all(r == 128000 for r in results)
        assert len(results) == 8

    def test_unknown_id_returns_none(self, monkeypatch):
        """lookup() for an id not in the JSON returns None (not crash)."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"gpt-4": {"context_window": 128000}}
            ),
        )
        assert ModelInfoLookup("openai").lookup("gpt-99-future") is None


class TestSchemaValidation:
    """Schema validation: the load-failure paths
    that the previous ContextWindowLookup didn't have to handle.
    """

    def test_wrong_schema_version_rejected(self, monkeypatch):
        """Mismatched schema_version -> loud load failure."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data({}, version=999),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")

    def test_missing_schema_version_rejected(self, monkeypatch):
        """Legacy flat shape (no schema_version) -> loud load failure."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": json.dumps({"gpt-4": 128000}),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")

    def test_top_level_not_dict_rejected(self, monkeypatch):
        """Top-level JSON is a list, not a dict -> loud load failure."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": json.dumps(["gpt-4", 128000]),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")

    def test_models_not_dict_rejected(self, monkeypatch):
        """'models' field is a list instead of dict -> loud load failure."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "provider": "openai",
                    "models": ["gpt-4"],
                }
            ),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")

    def test_entry_not_dict_rejected(self, monkeypatch):
        """A model entry is a string instead of a dict -> loud load failure."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data({"gpt-4": "not_a_dict"}),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")

    def test_context_window_wrong_type_rejected(self, monkeypatch):
        """context_window is a string instead of int -> loud load failure."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"gpt-4": {"context_window": "not_an_int"}}
            ),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")

    def test_capability_not_bool_rejected(self, monkeypatch):
        """Capability value is a string instead of bool -> loud load failure."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"gpt-4": {"capabilities": {"vision": "yes"}}}
            ),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")

    def test_capabilities_not_dict_rejected(self, monkeypatch):
        """capabilities field is a list instead of dict -> loud load failure."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"gpt-4": {"capabilities": ["vision"]}}
            ),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")

    def test_stale_audio_key_refuses_at_load(self, monkeypatch):
        """The hard split removed the shared "audio" key: a consumer
        file still carrying it refuses LOUD at load (the pinned
        vocabulary names the known set) -- it never rides inert."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"gpt-4": {"capabilities": {"audio": True}}}
            ),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")

    def test_pricing_not_dict_rejected(self, monkeypatch):
        """Pricing value is a number instead of dict -> loud load failure."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data({"gpt-4": {"pricing": 5.00}}),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")

    def test_pricing_rate_wrong_type_rejected(self, monkeypatch):
        """A pricing rate is a string instead of number -> loud load failure."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"gpt-4": {"pricing": {"input_per_million": "5.00"}}}
            ),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")

    def test_tier_wrong_type_rejected(self, monkeypatch):
        """tier is a number instead of str -> loud load failure."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"gpt-4": {"tier": 42}}
            ),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")

    def test_deprecated_wrong_type_rejected(self, monkeypatch):
        """deprecated is a string instead of bool -> loud load failure."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"gpt-4": {"deprecated": "yes"}}
            ),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")


class TestCapabilitiesParsing:
    """Tests for capability dict parsing."""

    def test_capability_true_parsed(self, monkeypatch):
        """Bool True in capabilities -> True in ModelInfo.capabilities."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"gpt-4": {"capabilities": {"vision": True}}}
            ),
        )
        info = ModelInfoLookup("openai").lookup("gpt-4")
        assert info.capabilities["vision"] is True

    def test_capability_false_parsed(self, monkeypatch):
        """Bool False in capabilities -> False in ModelInfo.capabilities."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"gpt-4": {"capabilities": {"vision": False}}}
            ),
        )
        info = ModelInfoLookup("openai").lookup("gpt-4")
        assert info.capabilities["vision"] is False

    def test_unknown_capability_key_rejected_loud(self, monkeypatch):
        """Capabilities keys are the pinned CAPABILITY_FIELDS
        vocabulary: an unknown key (e.g. a typo'd 'future_flag') is
        a LOUD load error, never a silently-loaded flag whose real
        counterpart __post_init__ False-fills. Forward-compat for a
        genuinely new capability = a deliberate CAPABILITY_FIELDS
        edit riding the release that adds it (the schema-pin law).
        """
        from llmkit.model_read import _parse_file

        raw = json.loads(_valid_data(
            {"gpt-4": {"capabilities": {"future_flag": True}}}
        ))
        with pytest.raises(ValueError, match="future_flag"):
            _parse_file(raw, "openai")


class TestPricingParsing:
    """Tests for pricing dict parsing + ModelPricing.complete."""

    def test_full_pricing_parsed(self, monkeypatch):
        """input + output + cached_input all parsed."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {
                    "gpt-5": {
                        "pricing": {
                            "input_per_million": 5.00,
                            "output_per_million": 25.00,
                            "cached_input_per_million": 1.25,
                        }
                    }
                }
            ),
        )
        info = ModelInfoLookup("openai").lookup("gpt-5")
        assert info.pricing.input_per_million == 5.00
        assert info.pricing.output_per_million == 25.00
        assert info.pricing.cached_input_per_million == 1.25
        # The membership law is `complete` (both base rates).
        assert info.pricing.complete is True

    def test_partial_pricing_is_not_complete(self):
        """Only input_per_million set -> not complete.

        The pricing table requires input + output; a model that
        has cached_input but is missing one of input/output
        doesn't belong there.
        """
        p = ModelPricing(input_per_million=5.00)
        assert p.complete is False

    def test_partial_pricing_output_only(self):
        """Only output_per_million set -> not complete."""
        p = ModelPricing(output_per_million=25.00)
        assert p.complete is False

    def test_full_pricing_complete(self):
        """Both base rates set -> complete (the table membership
        law); absent cached rate rides in as None (compute_cost
        bills cached at the input rate, the documented degrade)."""
        p = ModelPricing(input_per_million=5.00, output_per_million=25.00)
        assert p.complete is True
        assert p.cached_input_per_million is None


class TestLoadFailureRetry:
    """Tests for load failure retry behavior (same contract as the
    previous ContextWindowLookup).
    """

    def test_load_failure_retries(self, monkeypatch):
        """The corrupt read fails LOUD; the cache never commits, so the second lookup re-reads and succeeds."""
        call_count = 0

        def fake_read(self, encoding="utf-8"):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise OSError("file locked")
            return _valid_data({"gpt-4": {"context_window": 128000}})

        monkeypatch.setattr("llmkit.model_info.Path.read_text", fake_read)
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")
        # The cache never commits on failure, so the retry contract
        # survives: the next call re-reads and succeeds.
        assert lookup.lookup("gpt-4").context_window == 128000

    def test_load_failure_does_not_cache_empty(self, monkeypatch):
        """After a loud load failure, _cache stays None."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": (_ for _ in ()).throw(OSError("nope")),
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")
        assert lookup._cache is None

    def test_malformed_json_leaves_cache_none(self, monkeypatch):
        """A JSON decode error fails loud; nothing caches."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": "{ not valid json",
        )
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-4")
        assert lookup._cache is None


class TestReload:
    """Tests for reload() method."""

    def test_reload_clears_cache(self, monkeypatch):
        """reload() clears cache -- next lookup reloads from disk."""
        call_count = 0

        def fake_read(self, encoding="utf-8"):
            nonlocal call_count
            call_count += 1
            return _valid_data({"gpt-4": {"context_window": 128000}})

        monkeypatch.setattr("llmkit.model_info.Path.read_text", fake_read)
        lookup = ModelInfoLookup("openai")
        lookup.lookup("gpt-4")
        assert call_count == 1

        lookup.reload()
        lookup.lookup("gpt-4")
        assert call_count == 2

    def test_reload_idempotent(self):
        """reload() on a fresh instance is a no-op."""
        lookup = ModelInfoLookup("openai")
        lookup.reload()  # should not crash
        assert lookup._cache is None


class TestIterModels:
    """Tests for iter_models()."""

    def test_yields_all_entries(self, monkeypatch):
        """iter_models() yields a ModelInfo for each entry in the JSON."""
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {
                    "gpt-4": {"context_window": 128000},
                    "gpt-5": {"context_window": 200000},
                }
            ),
        )
        lookup = ModelInfoLookup("openai")
        ids = sorted(m.id for m in lookup.iter_models())
        assert ids == ["gpt-4", "gpt-5"]

    def test_iter_models_yields_cached_after_first_call(self, monkeypatch):
        """First iter_models() triggers load; second iter_models() uses cache."""
        call_count = 0

        def fake_read(self, encoding="utf-8"):
            nonlocal call_count
            call_count += 1
            return _valid_data({"gpt-4": {"context_window": 128000}})

        monkeypatch.setattr("llmkit.model_info.Path.read_text", fake_read)
        lookup = ModelInfoLookup("openai")
        list(lookup.iter_models())
        list(lookup.iter_models())
        assert call_count == 1


class TestModelInfoPostInit:
    """Tests for ModelInfo.__post_init__() -- capability keys default to False."""

    def test_capabilities_filled_with_false(self):
        """All CAPABILITY_FIELDS keys present in capabilities after construction."""
        info = ModelInfo(id="test", provider="openai")
        for key in CAPABILITY_FIELDS:
            assert info.capabilities[key] is False

    def test_existing_capabilities_preserved(self):
        """If caller passes some capabilities, they survive __post_init__."""
        info = ModelInfo(
            id="test", provider="openai", capabilities={"vision": True}
        )
        assert info.capabilities["vision"] is True
        # Other keys still default to False (the audio doors split in two)
        assert info.capabilities["audio_transcribe"] is False
        assert info.capabilities["audio_speak"] is False

    def test_pricing_field_default_none(self):
        """pricing defaults to None when not provided."""
        info = ModelInfo(id="test", provider="openai")
        assert info.pricing is None

    def test_deprecated_field_default_false(self):
        """deprecated defaults to False when not provided."""
        info = ModelInfo(id="test", provider="openai")
        assert info.deprecated is False

    def test_tier_field_default_empty_string(self):
        """tier defaults to empty string when not provided."""
        info = ModelInfo(id="test", provider="openai")
        assert info.tier == ""


class TestToDict:
    """Tests for ModelInfo.to_dict() -- serialises to a plain dict."""

    def test_to_dict_round_trip(self):
        """to_dict() carries every field with matching values."""
        info = ModelInfo(
            id="gpt-5",
            provider="openai",
            family="gpt",
            display_name="GPT-5",
            context_window=200000,
            max_output_tokens=16000,
            capabilities={"vision": True},
            pricing=ModelPricing(input_per_million=5.00, output_per_million=25.00),
            tier="flagship",
            deprecated=False,
        )
        d = info.to_dict()
        assert d["id"] == "gpt-5"
        assert d["provider"] == "openai"
        assert d["context_window"] == 200000
        assert d["capabilities"]["vision"] is True
        assert d["pricing"]["input_per_million"] == 5.00
        assert d["tier"] == "flagship"
        assert d["deprecated"] is False


class TestPrefixSets:
    """Behavioral flags are data.

    The reasoning and sampling-deprecation flags live in the bundled
    JSON as row/families fields (schema 4); ModelInfoLookup.flag()
    resolves them family-side per the spec-050 law. Adding a model
    family = data edit."""

    def test_openai_reasoning_flag_loaded(self):
        lookup = ModelInfoLookup("openai")
        assert lookup.flag("gpt-5", "reasoning_model") is True
        assert lookup.flag("o3-2025-04-16", "reasoning_model") is True
        assert lookup.flag("gpt-4o", "reasoning_model") is False

    def test_anthropic_sampling_deprecated_flag_loaded(self):
        lookup = ModelInfoLookup("anthropic")
        assert lookup.flag("claude-sonnet-5", "sampling_deprecated") is True
        assert lookup.flag("claude-opus-4-8-20261001", "sampling_deprecated") is True

    def test_gemini_family_rows_carry_capabilities(self):
        lookup = ModelInfoLookup("gemini")
        pro = lookup.family_lookup("gemini-3.1-pro-x")
        assert pro.raw["capabilities"]["thinking"] is True
        assert pro.raw["capabilities"]["tool_use"] is True
        flash = lookup.family_lookup("gemini-2.0-flash-x")
        assert flash.raw["capabilities"]["tool_use"] is True
        assert "thinking" not in flash.raw["capabilities"]
        assert lookup.defaults() == {
            "completion": True, "vision": True, "structured_output": True
        }

    def test_family_lookup_returns_private_copy(self, monkeypatch):
        data = _valid_data(
            {}, provider="openai",
            families=[{"prefix": "gpt-5", "capabilities": {"thinking": True},
                       "complete": True}],
        )
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": data,
        )
        lookup = ModelInfoLookup("openai")
        row = lookup.family_lookup("gpt-5.1")
        row.capabilities["thinking"] = False
        assert lookup.family_lookup("gpt-5.1").capabilities["thinking"] is True
        assert lookup.capabilities_for("gpt-5.1")["thinking"] is True

    def test_missing_flag_is_false(self):
        assert ModelInfoLookup("openai").flag("gpt-5", "sampling_deprecated") is False

    def test_ollama_has_no_behavioral_flags(self):
        assert ModelInfoLookup("ollama").flag("qwen3.8", "reasoning_model") is False

    def test_is_reasoning_model_uses_data(self):
        # The provider-level check routes through the JSON data:
        # a known reasoning model is True, a boundary lookalike is not.
        from llmkit.providers.openai.convert import _is_reasoning_model

        assert _is_reasoning_model("gpt-5.5-2025-08-07") is True
        assert _is_reasoning_model("o3-mini") is True
        # Boundary safety: 'gpt-50' must not match 'gpt-5'
        assert _is_reasoning_model("gpt-50-future") is False
        assert _is_reasoning_model("gpt-4o") is False

    def test_anthropic_sampling_gate_uses_data(self):
        # The sampling-deprecation gate reads the bundled data, variants
        # included (families rows serve the flag; data edit, not code edit).
        import os

        old_key = os.environ.get("ANTHROPIC_API_KEY")
        os.environ["ANTHROPIC_API_KEY"] = "test-key"
        try:
            from llmkit.providers.anthropic import AnthropicProvider

            p = AnthropicProvider()
            # variant ids read the flag through their families row
            assert p._supports_sampling("claude-sonnet-5") is False
            assert p._supports_sampling("claude-sonnet-5-20261001") is False
            assert p._supports_sampling("claude-opus-4-5") is True
        finally:
            if old_key is None:
                del os.environ["ANTHROPIC_API_KEY"]
            else:
                os.environ["ANTHROPIC_API_KEY"] = old_key

    def test_gemini_prefixes_load_from_data(self):
        # translate_gemini_entry infers caps from the JSON prefix sets.
        from llmkit.providers.gemini.models import translate_gemini_entry

        from llmkit.model_resolve import compose

        info = compose("gemini", "gemini-3.6-flash",
                       translate_gemini_entry({"name": "gemini-3.6-flash"}))
        assert info.capabilities["tool_use"] is True
        assert info.capabilities["thinking"] is True
        info2 = compose("gemini", "gemini-2.0-flash", translate_gemini_entry({"name": "gemini-2.0-flash"}))
        assert info2.capabilities["tool_use"] is True
        assert info2.capabilities["thinking"] is False

    def test_families_rejected_on_bad_shape(self, monkeypatch, tmp_path):
        bad = {
            "schema_version": SCHEMA_VERSION,
            "provider": "openai",
            "models": {"gpt-5": {"context_window": 1}},
            "defaults": {"completion": True},
            "families": [{"prefix": "gpt", "reasoning_model": "yes"}],
        }
        f = tmp_path / "openai_models.json"
        f.write_text(json.dumps(bad))
        monkeypatch.setattr(ModelInfoLookup, "_data_path", lambda self: f)
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.flag("gpt-5", "reasoning_model")


class TestCapabilityLadder:
    """The capability inference ladder.

    Tests the single implementation in ModelInfoLookup.capabilities_for():
    exact models entry > first matching caps_prefixes row > defaults.
    Covers complete-vs-overlay semantics, the boundary rule, and the
    schema 1 rejection.
    """

    def _lookup(self, monkeypatch, payload):
        """Build a ModelInfoLookup with a monkey-patched read_text."""
        data_str = json.dumps(payload)
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": data_str,
        )
        from llmkit.model_info import ModelInfoLookup

        return ModelInfoLookup(payload.get("provider", "test"))

    def test_exact_entry_wins(self, monkeypatch):
        """An exact models entry with a capabilities block is authoritative."""
        lookup = self._lookup(
            monkeypatch,
            {
                "schema_version": SCHEMA_VERSION,
                "provider": "test",
                "models": {
                    "my-model": {"context_window": 100, "capabilities": {"vision": True}},
                },
                "defaults": {"completion": True},
                "families": [
                    {"prefix": "my", "capabilities": {"audio_transcribe": True}},
                ],
            },
        )
        caps = lookup.capabilities_for("my-model")
        # Exact entry's capabilities block wins: vision=True (from entry),
        # completion=True (from defaults, absent in entry).
        # The prefix row's audio_transcribe=True must NOT appear (exact
        # entry wins over prefix rows).
        assert caps["vision"] is True
        assert caps["completion"] is True
        assert caps.get("audio_transcribe") is not True

    def test_prefix_overlay_on_defaults(self, monkeypatch):
        """A non-complete prefix row overlays on defaults."""
        lookup = self._lookup(
            monkeypatch,
            {
                "schema_version": SCHEMA_VERSION,
                "provider": "test",
                "models": {},
                "defaults": {"completion": True, "tool_use": True},
                "families": [
                    {"prefix": "my", "capabilities": {"vision": True}},
                ],
            },
        )
        caps = lookup.capabilities_for("my-model-xyz")
        # Overlay: completion/tool_use from defaults, vision from the row.
        assert caps["completion"] is True
        assert caps["tool_use"] is True
        assert caps["vision"] is True

    def test_prefix_complete_clears(self, monkeypatch):
        """A complete prefix row IS the full capability set (explicit-clear)."""
        lookup = self._lookup(
            monkeypatch,
            {
                "schema_version": SCHEMA_VERSION,
                "provider": "test",
                "models": {},
                "defaults": {"completion": True, "tool_use": True},
                "families": [
                    {"prefix": "whisper", "capabilities": {"audio_transcribe": True, "completion": False}, "complete": True},
                ],
            },
        )
        caps = lookup.capabilities_for("whisper-1")
        # Complete: exactly the row's caps. tool_use (from defaults) is
        # NOT present -- explicit-clear semantics.
        assert caps["audio_transcribe"] is True
        assert caps["completion"] is False
        assert "tool_use" not in caps

    def test_boundary_rule(self, monkeypatch):
        """A prefix does not match when the next char is not a boundary char."""
        lookup = self._lookup(
            monkeypatch,
            {
                "schema_version": SCHEMA_VERSION,
                "provider": "test",
                "models": {},
                "defaults": {"completion": True},
                "families": [
                    {"prefix": "gpt-5", "capabilities": {"thinking": True}},
                ],
            },
        )
        # gpt-5 matches gpt-5.5 (dot is a boundary char).
        assert lookup.capabilities_for("gpt-5.5")["thinking"] is True
        # gpt-5 does NOT match gpt-50 (digit is not a boundary char).
        assert lookup.capabilities_for("gpt-50-future").get("thinking") is not True
        # gpt-5 matches exactly.
        assert lookup.capabilities_for("gpt-5")["thinking"] is True

    def test_no_match_falls_to_defaults(self, monkeypatch):
        """Unknown id with no matching row gets the defaults block."""
        lookup = self._lookup(
            monkeypatch,
            {
                "schema_version": SCHEMA_VERSION,
                "provider": "test",
                "models": {},
                "defaults": {"completion": True, "tool_use": True},
                "families": [
                    {"prefix": "known", "capabilities": {"vision": True}},
                ],
            },
        )
        caps = lookup.capabilities_for("unknown-model-9999")
        assert caps == {"completion": True, "tool_use": True}

    def test_first_matching_row_wins(self, monkeypatch):
        """File order is significant: first match wins, no merge."""
        lookup = self._lookup(
            monkeypatch,
            {
                "schema_version": SCHEMA_VERSION,
                "provider": "test",
                "models": {},
                "defaults": {"completion": True},
                "families": [
                    {"prefix": "my", "capabilities": {"vision": True}},
                    {"prefix": "my", "capabilities": {"audio_transcribe": True}},
                ],
            },
        )
        caps = lookup.capabilities_for("my-model")
        # First row wins: vision=True, audio NOT present (no merge).
        assert caps["vision"] is True
        assert caps.get("audio_transcribe") is not True

    def test_schema_1_rejected(self, monkeypatch, tmp_path):
        """Schema 1 files (no defaults block) are rejected: empty cache."""
        import json as _json

        from llmkit.model_info import ModelInfoLookup

        schema1 = {
            "schema_version": 1,
            "provider": "openai",
            "models": {"gpt-5": {"context_window": 100}},
        }
        f = tmp_path / "openai_models.json"
        f.write_text(_json.dumps(schema1))

        def _patched(self):
            return f

        monkeypatch.setattr(ModelInfoLookup, "_data_path", _patched)
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-5")

    def test_defaults_required_in_schema_2(self, monkeypatch, tmp_path):
        """A schema 2 file missing the defaults block is rejected."""
        import json as _json

        from llmkit.model_info import ModelInfoLookup

        missing_defaults = {
            "schema_version": SCHEMA_VERSION,
            "provider": "openai",
            "models": {"gpt-5": {"context_window": 100}},
        }
        f = tmp_path / "openai_models.json"
        f.write_text(_json.dumps(missing_defaults))

        def _patched(self):
            return f

        monkeypatch.setattr(ModelInfoLookup, "_data_path", _patched)
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-5")

    def test_caps_prefixes_bad_shape_rejected(self, monkeypatch, tmp_path):
        """A caps_prefixes row with a non-dict caps is a hard load error."""
        import json as _json

        from llmkit.model_info import ModelInfoLookup

        bad = {
            "schema_version": SCHEMA_VERSION,
            "provider": "openai",
            "models": {"gpt-5": {"context_window": 100}},
            "defaults": {"completion": True},
            "families": [
                {"prefix": "gpt", "capabilities": "not-a-dict"},
            ],
        }
        f = tmp_path / "openai_models.json"
        f.write_text(_json.dumps(bad))

        def _patched(self):
            return f

        monkeypatch.setattr(ModelInfoLookup, "_data_path", _patched)
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.lookup("gpt-5")

class TestErrorTaxonomy:
    """The error_taxonomy block: accessors, lowercasing, validation
    (spec 050 / 090)."""

    def test_accessors_round_trip(self, monkeypatch):
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"gpt-5": {"context_window": 1}},
                error_taxonomy={
                    "billing_codes": ["Insufficient_Quota", "credit_balance_exhausted"],
                    "billing_phrases": ["Check Your Plan And Billing Details"],
                },
            ),
        )
        lookup = ModelInfoLookup("openai")
        assert lookup.billing_codes() == frozenset(
            {"insufficient_quota", "credit_balance_exhausted"}
        )
        assert lookup.billing_phrases() == (
            "check your plan and billing details",
        )

    def test_absent_block_defaults_to_empty(self, monkeypatch):
        # The masked bug: the payload was openai-shaped
        # and passed ONLY via the silent degrade. The real contract: a
        # valid gemini file without an error_taxonomy block.
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"gpt-5": {"context_window": 1}}, provider="gemini"
            ),
        )
        lookup = ModelInfoLookup("gemini")
        assert lookup.billing_codes() == frozenset()
        assert lookup.billing_phrases() == ()

    def test_partial_block_defaults_missing_field_to_empty(self, monkeypatch):
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"m": {"context_window": 1}},
                error_taxonomy={"billing_codes": ["x"]},
            ),
        )
        lookup = ModelInfoLookup("openai")
        assert lookup.billing_codes() == frozenset({"x"})
        assert lookup.billing_phrases() == ()

    def test_taxonomy_not_dict_rejected(self, monkeypatch, tmp_path):
        import json

        from llmkit.model_info import ModelInfoLookup

        bad = {
            "schema_version": SCHEMA_VERSION,
            "provider": "openai",
            "models": {"gpt-5": {"context_window": 1}},
            "defaults": {"completion": True},
            "error_taxonomy": "not-a-dict",
        }
        f = tmp_path / "openai_models.json"
        f.write_text(json.dumps(bad))

        def _patched(self):
            return f

        monkeypatch.setattr(ModelInfoLookup, "_data_path", _patched)
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.billing_codes()

    def test_billing_codes_wrong_element_rejected(self, monkeypatch, tmp_path):
        import json

        from llmkit.model_info import ModelInfoLookup

        bad = {
            "schema_version": SCHEMA_VERSION,
            "provider": "openai",
            "models": {"gpt-5": {"context_window": 1}},
            "defaults": {"completion": True},
            "error_taxonomy": {"billing_codes": ["ok", 42]},
        }
        f = tmp_path / "openai_models.json"
        f.write_text(json.dumps(bad))

        def _patched(self):
            return f

        monkeypatch.setattr(ModelInfoLookup, "_data_path", _patched)
        lookup = ModelInfoLookup("openai")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.billing_codes()

    def test_empty_string_phrase_rejected(self, monkeypatch, tmp_path):
        import json

        from llmkit.model_info import ModelInfoLookup

        bad = {
            "schema_version": SCHEMA_VERSION,
            "provider": "ollama",
            "models": {"m": {"context_window": 1}},
            "defaults": {"completion": True},
            "error_taxonomy": {"billing_phrases": [""]},
        }
        f = tmp_path / "ollama_models.json"
        f.write_text(json.dumps(bad))

        def _patched(self):
            return f

        monkeypatch.setattr(ModelInfoLookup, "_data_path", _patched)
        lookup = ModelInfoLookup("ollama")
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            lookup.billing_phrases()

    def test_reload_clears_taxonomy(self, monkeypatch, tmp_path):
        import json

        from llmkit.model_info import ModelInfoLookup

        good = {
            "schema_version": SCHEMA_VERSION,
            "provider": "openai",
            "models": {"gpt-5": {"context_window": 1}},
            "defaults": {"completion": True},
            "error_taxonomy": {"billing_codes": ["a"]},
        }
        f = tmp_path / "openai_models.json"
        f.write_text(json.dumps(good))

        def _patched(self):
            return f

        monkeypatch.setattr(ModelInfoLookup, "_data_path", _patched)
        lookup = ModelInfoLookup("openai")
        assert lookup.billing_codes() == frozenset({"a"})
        lookup.reload()
        assert lookup.billing_codes() == frozenset({"a"})  # reloads fine

    def test_bundled_files_carry_taxonomy(self):
        # The four bundled provider files all parse with the new
        # accessors; OpenAI/Anthropic carry codes, Ollama phrases,
        # Gemini neither (spec 090 data section).
        assert ModelInfoLookup("openai").billing_codes() == frozenset({
            "insufficient_quota",
            "credit_balance_exhausted",
            "organization_usage_limit_exceeded",
            "organization_spend_limit_exceeded",
            "project_spend_limit_exhausted",
        })
        assert ModelInfoLookup("openai").billing_phrases() == (
            "check your plan and billing details",
        )
        assert ModelInfoLookup("anthropic").billing_codes() == frozenset({
            "billing_limit_error",
            "over_limit_error",
        })
        assert ModelInfoLookup("anthropic").billing_phrases() == ()
        assert ModelInfoLookup("gemini").billing_codes() == frozenset()
        assert ModelInfoLookup("gemini").billing_phrases() == ()
        assert ModelInfoLookup("ollama").billing_codes() == frozenset()
        assert ModelInfoLookup("ollama").billing_phrases() == (
            "insufficient credit",
            "insufficient credits",
        )


# ---------------------------------------------------------------------------
# The boundary-char set has a single source for the whole
# library (the OpenAI reasoning check no longer keeps a private copy)
# ---------------------------------------------------------------------------


def test_boundary_chars_single_source():
    from llmkit.model_info_parse import PREFIX_BOUNDARY_CHARS
    assert PREFIX_BOUNDARY_CHARS == frozenset("-./:")


def test_reasoning_prefix_boundary_still_correct():
    from llmkit.providers.openai.convert import _is_reasoning_model

    assert _is_reasoning_model("o3") is True
    assert _is_reasoning_model("o3-mini") is True
    assert _is_reasoning_model("o30-mini") is False
    assert _is_reasoning_model("gpt-5") is True
    assert _is_reasoning_model("gpt-50-future") is False


# ---------------------------------------------------------------------------
# Strict key allowlists: unknown keys must fail the load LOUD, naming the
# offender -- silent degradation hides typos (typo'd context_window ->
# no context, typo'd pricing -> compute_cost None). The bundled JSON ships
# in the same wheel as the loader. _meta / _note are plain known keys --
# no prefix special-casing.
# ---------------------------------------------------------------------------


def _assert_rejected(monkeypatch, payload: dict):
    """A strict-key violation fails the whole load LOUD."""
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": json.dumps(payload),
    )
    lookup = ModelInfoLookup("openai")
    with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
        lookup._ensure_loaded()


def test_unknown_top_level_key_rejected(monkeypatch):
    _assert_rejected(monkeypatch, {
        "schema_version": SCHEMA_VERSION,
        "provider": "openai",
        "defaults": {},
        "models": {"gpt-4": {"context_window": 128000}},
        "schema_verson": 2,  # typo
    })


def test_unknown_model_entry_key_rejected(monkeypatch):
    """A typo'd per-model key (the motivating case) fails the load."""
    _assert_rejected(monkeypatch, {
        "schema_version": SCHEMA_VERSION,
        "provider": "openai",
        "defaults": {},
        "models": {"gpt-4": {"context_widnow": 128000}},  # typo
    })


def test_unknown_pricing_key_rejected(monkeypatch):
    _assert_rejected(monkeypatch, {
        "schema_version": SCHEMA_VERSION,
        "provider": "openai",
        "defaults": {},
        "models": {"gpt-4": {
            "pricing": {"input_per_million": 1.0, "output_per_million": 2.0,
                        "output_per_milion": 2.0},  # typo
        }},
    })


def test_meta_and_note_are_known_keys(monkeypatch):
    """_meta (file) and _note (per-model) are regular allowed keys."""
    data = {
        "schema_version": SCHEMA_VERSION,
        "provider": "openai",
        "_meta": {"source": "x", "verified_at": "2026-09-19"},
        "defaults": {},
        "models": {"gpt-4": {"context_window": 128000, "_note": "verified"}},
    }
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": json.dumps(data),
    )
    lookup = ModelInfoLookup("openai")
    lookup._ensure_loaded()
    assert lookup.load_succeeded() is True
    assert lookup.lookup("gpt-4").context_window == 128000


def test_onnx_recipe_keys_allowed_only_for_onnx(monkeypatch):
    """onnx's task/io/task_config are spec-106 fields the onnx
    provider reads from the raw entry; they are allowed in
    onnx_models.json but rejected in every other provider's file.
    (v2 io contract: the v1 embedding_dim/preprocess keys are gone.)"""
    ok = {
        "schema_version": SCHEMA_VERSION,
        "provider": "onnx",
        "defaults": {"embed_images": True, "completion": False},
        "models": {"m": {
            "capabilities": {"embed_images": True, "completion": False},
            "task": "embedding",
            "io": {"input": {"modality": "image"}},
        }},
    }
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": json.dumps(ok),
    )
    lookup = ModelInfoLookup("onnx")
    lookup._ensure_loaded()
    assert lookup.load_succeeded() is True

    # the same entry in an openai file is a data error
    bad = dict(ok, provider="openai")
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": json.dumps(bad),
    )
    lookup2 = ModelInfoLookup("openai")
    with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
        lookup2._ensure_loaded()


def test_unknown_caps_row_key_rejected(monkeypatch):
    _assert_rejected(monkeypatch, {
        "schema_version": SCHEMA_VERSION,
        "provider": "openai",
        "defaults": {},
        "families": [
            {"prefix": "gpt-5", "capabilities": {"thinking": True}, "compleet": True}
        ],
        "models": {},
    })


def test_unknown_error_taxonomy_key_rejected(monkeypatch):
    _assert_rejected(monkeypatch, {
        "schema_version": SCHEMA_VERSION,
        "provider": "openai",
        "defaults": {},
        "error_taxonomy": {"billing_codes": ["insufficient_quota"],
                           "billing_code": ["typo"]},
        "models": {},
    })


# =====================================================================
# THE RESOLUTION LADDER (spec 050): the
# provenance stamps, the family matcher, the ladder order, the
# consumer-data seam. One process for every provider fact.
# =====================================================================


class TestFamilyLookup:
    """family_lookup: boundary-safe longest-prefix over the bundled
    table, source-stamped, never mutating the shared cache row."""

    def test_variant_tag_resolves_family_row(self, monkeypatch):
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"qwen3.8": {"context_window": 262144}},
                provider="ollama",
                families=[{"prefix": "qwen3.8", "context_window": 262144}]),
        )
        lk = ModelInfoLookup("ollama")
        assert lk.lookup("qwen3.8:27b-mtp-bf16") is None
        row = lk.family_lookup("qwen3.8:27b-mtp-bf16")
        assert row is not None
        assert row.context_window == 262144
        assert row.source == "bundled-family"

    def test_boundary_negative_near_name_family(self, monkeypatch):
        # qwen3.8 must NOT claim qwen3.85-thing (the next char '5'
        # is not a boundary char) -- the honest-None step, and
        # pricing's own documented law carried into model_info.
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"qwen3.8": {"context_window": 262144}},
                provider="ollama",
                families=[{"prefix": "qwen3.8", "context_window": 262144}]),
        )
        lk = ModelInfoLookup("ollama")
        assert lk.family_lookup("qwen3.85-thing") is None

    def test_longest_prefix_wins(self, monkeypatch):
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"qwen3": {"context_window": 32768},
                 "qwen3.8": {"context_window": 262144}},
                provider="ollama",
                families=[{"prefix": "qwen3", "context_window": 32768},
                          {"prefix": "qwen3.8", "context_window": 262144}]),
        )
        lk = ModelInfoLookup("ollama")
        row = lk.family_lookup("qwen3.8:9b")
        assert row is not None and row.context_window == 262144
        # A tag only the short family matches takes the short one
        row2 = lk.family_lookup("qwen3-coder")
        assert row2 is not None and row2.context_window == 32768

    def test_family_row_is_a_copy_never_cache_mutation(self, monkeypatch):
        # The singleton row is shared process-wide: a provenance
        # stamp from a family query must not leak into a later
        # exact lookup of the same key.
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"qwen3.8": {"context_window": 262144}},
                provider="ollama",
                families=[{"prefix": "qwen3.8", "context_window": 262144}]),
        )
        lk = ModelInfoLookup("ollama")
        family = lk.family_lookup("qwen3.8:27b")
        assert family is not None and family.source == "bundled-family"
        exact = lk.lookup("qwen3.8")
        assert exact is not None and exact.source != "bundled-family"


class TestProvenanceStamps:
    """ModelInfo.source / fetched_at: the promotion."""

    @pytest.fixture(autouse=True)
    def _isolate_singleton(self):
        # resolve() reads the process-wide get_lookup() singleton.
        # Reset BEFORE (a prior test's table may be cached) and
        # AFTER (this test's monkeypatched table must never leak
        # into later consumers -- the singleton outlives the
        # monkeypatch). The module's sanctioned isolation hook.
        _reset_lookups()
        yield
        _reset_lookups()

    def test_default_source_is_empty_string(self):
        info = ModelInfo(id="x", provider="openai")
        assert info.source == ""
        assert info.fetched_at is None

    def test_resolve_stamps_every_step(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"known": {"context_window": 1}},
                provider="openai",
                families=[{"prefix": "fam", "context_window": 2}]),
        )
        # live wins
        live = ModelInfo(id="anything", provider="openai",
                         context_window=123)
        r = resolve("openai", "anything", fetch_hook=lambda mid: live)
        assert r.source == "live" and r.fetched_at is not None
        # bundled exact
        assert resolve("openai", "known").source == "bundled-exact"
        # bundled family
        assert resolve("openai", "fam:9b").source == "bundled-family"
        # honest none
        assert resolve("openai", "nowhere") is None


class TestResolveLadderOrder:
    """The six-step order, each boundary pinned."""

    @pytest.fixture(autouse=True)
    def _isolate_singleton(self):
        _reset_lookups()
        yield
        _reset_lookups()

    def test_hook_raising_degrades_loud_to_family(self, monkeypatch, caplog):
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"qwen3.8": {"context_window": 262144}},
                provider="ollama",
                families=[{"prefix": "qwen3.8", "context_window": 262144}]),
        )
        def bad_hook(mid):
            from llmkit.errors import LLMKitProviderError
            raise LLMKitProviderError("ollama", 503, "server down")
        import logging
        with caplog.at_level(logging.WARNING, logger="llmkit.model_info"):
            r = resolve("ollama", "qwen3.8:27b", fetch_hook=bad_hook)
        assert r is not None and r.source == "bundled-family"
        assert any("degrading" in rec.message for rec in caplog.records)

    def test_hook_negative_none_continues_ladder(self, monkeypatch):
        # None from the hook is an honest negative ("not on the
        # server"), not a failure -- the ladder continues to JSON.
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"known": {"context_window": 1}},
                provider="openai"),
        )
        r = resolve("openai", "known", fetch_hook=lambda mid: None)
        assert r is not None and r.source == "bundled-exact"

    def test_consumer_exact_ahead_of_bundled_family(self, monkeypatch, tmp_path):
        # CONSTRUCT THE CONSUMER DATA FIRST: the monkeypatch on
        # llmkit.model_info.Path.read_text is module-wide and
        # would intercept ConsumerModelData's own file read -- the
        # consumer table would silently hold the BUNDLED fake
        # data instead of its real file (the pinning run caught it:
        # exact missed, the ladder fell to bundled-family).
        cfile = tmp_path / "consumer.json"
        cfile.write_text(_valid_data(
            {"fam:7b": {"context_window": 999}},
            provider="openai"))
        cd = ConsumerModelData("openai", str(cfile))
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"fam": {"context_window": 2}},
                provider="openai"),
        )
        # fam:7b is a family match for bundled "fam" but the
        # consumer's exact row claims it first.
        r = resolve("openai", "fam:7b", consumer=cd)
        assert r.source == "consumer-exact" and r.context_window == 999

    def test_bundled_exact_never_overridden_by_consumer(self, monkeypatch, tmp_path):
        # Same ordering law: the consumer data reads its REAL
        # file before the module-wide monkeypatch lands.
        cfile = tmp_path / "consumer.json"
        cfile.write_text(_valid_data(
            {"known": {"context_window": 999}},
            provider="openai"))
        cd = ConsumerModelData("openai", str(cfile))
        monkeypatch.setattr(
            "llmkit.model_info.Path.read_text",
            lambda self, encoding="utf-8": _valid_data(
                {"known": {"context_window": 1}},
                provider="openai"),
        )
        r = resolve("openai", "known", consumer=cd)
        assert r.source == "bundled-exact" and r.context_window == 1


class TestConsumerModelData:
    """Consumer-provided data: strict validation, per-instance,
    file-order precedence, malformed fails loud."""

    def test_consumer_file_needs_no_defaults_block(self, tmp_path):
        f = tmp_path / "nodefaults.json"
        f.write_text(json.dumps({"schema_version": SCHEMA_VERSION,
                                  "models": {}}))
        ConsumerModelData("openai", str(f))  # accepted

    def test_consumer_caps_prefix_fills_unknown_id(self, tmp_path):
        from llmkit.model_resolve import compose
        f = tmp_path / "caps.json"
        f.write_text(json.dumps({
            "schema_version": SCHEMA_VERSION, "models": {},
            "families": [{"prefix": "zzz-custom",
                               "capabilities": {"vision": True}}]}))
        cd = ConsumerModelData("openai", str(f))
        assert cd.family_capabilities("zzz-custom-1") == ({"vision": True}, False)
        assert cd.family_capabilities("other") is None
        got = compose("openai", "zzz-custom-1", consumer=cd).capabilities
        assert got.get("vision") is True
        # no rung knows the id without the consumer: an honest None
        assert compose("openai", "zzz-custom-1") is None

    def test_bundled_answer_beats_consumer_caps(self, tmp_path):
        from llmkit.model_resolve import compose
        f = tmp_path / "caps2.json"
        f.write_text(json.dumps({
            "schema_version": SCHEMA_VERSION, "models": {},
            "families": [{"prefix": "gpt-4o",
                               "capabilities": {"vision": False}}]}))
        cd = ConsumerModelData("openai", str(f))
        assert (compose("openai", "gpt-4o", consumer=cd).capabilities
                == compose("openai", "gpt-4o").capabilities)

    def test_malformed_file_raises_at_construction(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"schema_version": SCHEMA_VERSION,
                                    "models": {},
                                    "defaults": ["not", "a", "dict"]}))
        try:
            ConsumerModelData("openai", str(bad))
            raise AssertionError("malformed consumer file accepted")
        except LLMKitConfigurationError:
            pass  # the strict loader's law: fail loud at construction, typed

    def test_consumer_file_without_defaults_is_accepted(self, tmp_path):
        # The bundle's defaults block is the one trust
        # fallback; a consumer file need not declare one.
        ok = tmp_path / "ok.json"
        ok.write_text(json.dumps({"schema_version": SCHEMA_VERSION,
                                   "models": {}}))
        ConsumerModelData("openai", str(ok))

    def test_consumer_caps_prefix_rows_fill_capability_gap(self, tmp_path):
        from llmkit.model_resolve import compose
        f = tmp_path / "c.json"
        f.write_text(json.dumps({
            "schema_version": SCHEMA_VERSION, "models": {},
            "families": [{"prefix": "zz-custom",
                               "capabilities": {"vision": True}}]}))
        cd = ConsumerModelData("openai", str(f))
        assert cd.family_capabilities("zz-custom-1") == ({"vision": True}, False)
        assert cd.family_capabilities("other") is None
        got = compose("openai", "zz-custom-1", consumer=cd).capabilities
        assert got.get("vision") is True

    def test_file_order_is_precedence_exact(self, tmp_path):
        first = tmp_path / "a.json"
        second = tmp_path / "b.json"
        first.write_text(_valid_data({"k": {"context_window": 1}},
                                      provider="openai"))
        second.write_text(_valid_data({"k": {"context_window": 2}},
                                      provider="openai"))
        cd = ConsumerModelData("openai", str(first), str(second))
        assert cd.exact("k").context_window == 1

    def test_family_longest_prefix_across_files(self, tmp_path):
        first = tmp_path / "a.json"
        second = tmp_path / "b.json"
        first.write_text(_valid_data({}, provider="openai",
                                      families=[{"prefix": "fam", "context_window": 1}]))
        second.write_text(_valid_data(
            {}, provider="openai",
            families=[{"prefix": "fam:7b", "context_window": 2}]))
        cd = ConsumerModelData("openai", str(first), str(second))
        # longest prefix wins across ALL files
        assert cd.family("fam:7b-x").context_window == 2
        assert cd.family("fam:9b").context_window == 1

    def test_no_paths_is_a_configuration_error(self):
        try:
            ConsumerModelData("openai")
            raise AssertionError("empty consumer data accepted")
        except LLMKitConfigurationError:
            pass


def test_private_copy_shares_nothing_mutable_with_the_cache():
    # The private-copy law, iterated over the dataclass fields: a row
    # handed out by the lookup shares nothing mutable with the
    # process-wide cache. A NEW mutable field fails loud here instead
    # of sharing silently (the copy list must learn it).
    import dataclasses

    from llmkit.model_info import ModelInfo, ModelInfoLookup
    from llmkit.pricing import ModelPricing

    names = [f.name for f in dataclasses.fields(ModelInfo)]
    filler = dict(
        id="tripwire/x-1",
        provider="mock",
        family="mock",
        display_name="Tripwire",
        context_window=1000,
        max_output_tokens=100,
        default_max_tokens=10,
        capabilities={"completion": True},
        pricing=ModelPricing(
            input_per_million=1.0,
            output_per_million=2.0,
            tiers=["t1"],
        ),
        tier="exact",
        deprecated=False,
        reasoning_model=False,
        sampling_deprecated=False,
        reasoning_profile=None,
        source="bundled",
        fetched_at=None,
        field_sources={"tier": "bundled"},
        api_caps={"vision": True},
        api_caps_exhaustive=False,
        raw={"deep": {"leaf": [1, 2]}},
    )
    if "consumer_reasoning_block" in names:
        # set when the runtime stamp field exists: the mutable-set
        # probe needs a non-None value to prove the copy
        filler["consumer_reasoning_block"] = {"profiles": {"p": {}}}
    info = ModelInfo(**{n: filler.get(n) for n in names})
    row = ModelInfoLookup._private_copy(info)
    may_share = {
        "id", "provider", "family", "display_name", "tier", "source",
        "deprecated", "context_window", "max_output_tokens",
        "default_max_tokens", "reasoning_model", "sampling_deprecated",
        "reasoning_profile", "fetched_at", "api_caps_exhaustive",
    }
    assert set(may_share) <= set(names)
    mutable = set(names) - may_share
    assert mutable == {
        "capabilities", "pricing", "field_sources", "api_caps",
        "consumer_reasoning_block", "raw",
    }, mutable
    for name in may_share:
        assert getattr(row, name) == getattr(info, name), name
    for name in mutable:
        theirs, mine = getattr(row, name), getattr(info, name)
        if theirs is not None:
            assert theirs is not mine, f"{name} shares state with the cache"
    assert row.raw["deep"] is not info.raw["deep"]
    assert row.pricing.tiers is not info.pricing.tiers
    row.capabilities["completion"] = False
    assert info.capabilities["completion"] is True


def test_bundled_family_candidates_skip_exact_keys():
    # The bundled EXACT MODEL row never claims family (the exact
    # rung owns the id); an equal-id FAMILY row still answers
    # (prefix equality is boundary-safe -- gemini's data relies
    # on it).
    from llmkit.model_info import (
        FAMILY_ROW, MODEL_ROW, ModelInfo, ModelInfoLookup, _Loaded,
    )

    def _row(mid: str) -> ModelInfo:
        return ModelInfo(id=mid, provider="openai", family="openai",
                         display_name=mid, context_window=1000,
                         max_output_tokens=100, capabilities={})

    lk = ModelInfoLookup.__new__(ModelInfoLookup)
    # The __new__ face assigns the era record directly (the read
    # properties ride the pointer; there is no constructor here).
    row = _row("zzz-m30")
    lk._loaded = _Loaded(
        cache={"zzz-m30": row},
        family_rows=(row,),
    )
    cands = ModelInfoLookup._family_candidates(lk, "zzz-m30")
    assert len(cands) == 1 and cands[0].id == "zzz-m30"
    # The named sort constants carry the tie law: a model row
    # answers before a family row on a prefix-length tie.
    assert (MODEL_ROW, FAMILY_ROW) == (0, 1)


def test_private_parse_names_stay_off_the_public_surface():
    from llmkit import model_info
    assert "_parse_model_entry" not in model_info.__all__
    assert "PREFIX_BOUNDARY_CHARS" not in model_info.__all__



def test_lookup_reset_hook_is_private():
    import llmkit.model_info as mi

    assert callable(mi._reset_lookups)


def test_machinery_names_stay_off_the_public_surface():
    from llmkit import model_info
    assert "_FLAG_NAMES" not in model_info.__all__
    assert "_Loaded" not in model_info.__all__
    assert "_provider_declares_stub" not in model_info.__all__
    # Explicit re-export: the module attributes stay importable.
    import llmkit.model_info as mi
    assert callable(mi._provider_declares_stub)
    # The old public-facing name is gone: an outside import of it
    # fails loud at collection instead of working by accident.
    assert not hasattr(mi, "reset_lookups_for_tests")


def test_scalar_fields_partition_dataclass_fields():
    """The curated scalar set and the exclusion set partition the
    ModelInfo dataclass: every field named by exactly one of the
    two, so a new dataclass field fails loud (the import-time fire
    names it) instead of silently falling out of the scalar merge."""
    import dataclasses

    from llmkit.model_resolve import _SCALAR_FIELDS, _SCALAR_FIELDS_EXCLUDED

    names = {f.name for f in dataclasses.fields(ModelInfo)}
    scalar = set(_SCALAR_FIELDS)
    excluded = set(_SCALAR_FIELDS_EXCLUDED)
    assert scalar | excluded == names
    assert scalar & excluded == set()


class TestFlagFamilyFallback:
    """flag() falls back to families rows only: an exact model key's
    flag never leaks onto its variants (spec 050)."""


    def test_exact_model_key_flag_does_not_leak_to_variant(self, monkeypatch):
        data = _valid_data(
            models={"gpt-5": {"context_window": 400000, "reasoning_model": True}},
            families=[{"prefix": "gpt-5", "capabilities": {"thinking": True}}],
        )
        monkeypatch.setattr("llmkit.model_info.Path.read_text", lambda p, **k: data)
        lookup = ModelInfoLookup("openai")
        assert lookup.flag("gpt-5", "reasoning_model") is True
        assert lookup.flag("gpt-5-mini", "reasoning_model") is False


    def test_family_row_flag_still_serves_variants(self, monkeypatch):
        data = _valid_data(
            models={},
            families=[{"prefix": "gpt-5", "reasoning_model": True}],
        )
        monkeypatch.setattr("llmkit.model_info.Path.read_text", lambda p, **k: data)
        lookup = ModelInfoLookup("openai")
        assert lookup.flag("gpt-5-mini", "reasoning_model") is True

    def test_flag_unknown_name_refuses_loud(self):
        # The allowlist face: a real non-behavioral field name refuses
        # instead of reading it through getattr (the raise precedes
        # _ensure_loaded, so the face is owed no bundle read).
        from llmkit.errors import LLMKitRequestError

        with pytest.raises(LLMKitRequestError, match="unknown flag"):
            ModelInfoLookup("openai").flag("gpt-5", "context_window")

    def test_family_row_serves_variant_through_resolve(self):
        # The measured face: a families row makes the variant id resolve
        # as bundled-family carrying the flag (data edit, not code edit).
        row = resolve("anthropic", "claude-sonnet-5-20261001")
        assert row is not None
        assert row.source == "bundled-family"
        assert row.sampling_deprecated is True


class TestDataPathGuard:
    """The provider key must name its own bundle: a key that resolves
    inside data/ under ANOTHER provider's name is refused."""


    def test_cross_provider_key_is_refused(self):
        lookup = ModelInfoLookup("openai/../anthropic")
        with pytest.raises(
            LLMKitConfigurationError, match="escapes or crosses the bundled data"
        ):
            lookup._data_path()

    def test_null_byte_key_refuses(self):
        # A NUL in the key makes Path.resolve() refuse with ValueError;
        # the guard's wall maps it to the typed configuration error.
        lookup = ModelInfoLookup("openai\x00x")
        with pytest.raises(
            LLMKitConfigurationError, match="cannot resolve data path"
        ):
            lookup._data_path()


def test_parser_refuses_bool_rate():
    # The schema boundary: a JSON true rate refuses typed the same way
    # a string rate does (the nonnegative-finite-number contract);
    # coerce_pricing's typed-passthrough stays the trust boundary.
    from llmkit.model_read import _parse_file

    payload = {"schema_version": 4, "provider": "openai",
               "models": {"m": {"pricing": {"input_per_million": True,
                                            "output_per_million": 1.0}}},
               "defaults": {}}
    with pytest.raises(ValueError) as ei:
        _parse_file(payload, "openai")
    assert "is bool" in str(ei.value)


def test_defaults_non_string_key_names_the_key_type():
    # A non-string key never reaches the capability-key check: the
    # dedicated message names the key's type, not the value's.
    from llmkit.model_read import _parse_defaults

    with pytest.raises(ValueError) as ei:
        _parse_defaults({"defaults": {42: True}}, "openai")
    assert "defaults key 42" in str(ei.value)
    assert "is int, expected str" in str(ei.value)


# -- the route-keyed minimum_output_cap row (the bundle grace) ---

def test_minimum_output_cap_row_loads_and_carries_the_route_floor():
    from llmkit.model_read import _parse_file
    raw = copy.deepcopy(json.load(
        open("src/llmkit/data/openai_models.json", encoding="utf-8")))
    res = _parse_file(raw, "openai")
    assert res.minimum_cap["openai-responses"] == 16


def test_minimum_output_cap_refuses_non_int_and_bool_and_non_dict():
    from llmkit.model_read import _parse_file
    raw = copy.deepcopy(json.load(
        open("src/llmkit/data/openai_models.json", encoding="utf-8")))
    raw["minimum_output_cap"] = "sixteen"
    with pytest.raises(ValueError, match="route-keyed object"):
        _parse_file(raw, "openai")
    raw["minimum_output_cap"] = {"openai-responses": "16"}
    with pytest.raises(ValueError, match="positive int"):
        _parse_file(raw, "openai")
    raw["minimum_output_cap"] = {"openai-responses": True}
    with pytest.raises(ValueError, match="positive int"):
        _parse_file(raw, "openai")
    raw["minimum_output_cap"] = {"openai-responses": 0}
    with pytest.raises(ValueError, match="positive int"):
        _parse_file(raw, "openai")