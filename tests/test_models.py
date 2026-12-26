"""Tests for the canonical ModelInfo shape and per-provider translation.

These tests live at the library level because the shape is the
library's contract. They pin the translation from each provider's
native response into the canonical shape, and pin the render
function output so consumers can rely on it.
"""

from __future__ import annotations

import pytest

from llmkit.errors import LLMKitMalformedResponseError
from llmkit.model_info import CAPABILITY_FIELDS, ModelInfo
from llmkit.model_resolve import compose as _compose
from llmkit.models import (
    render_capabilities,
    translate_anthropic_entry as _t_anthropic,
    translate_ollama_entry as _t_ollama,
    translate_openai_entry as _t_openai,
)


def _full_ollama(resp, **kw):
    return _full(_t_ollama(resp, **kw))


def _full(live):
    """The composed row: a partial live row merged with the bundle (spec 050)."""
    return _compose(live.provider, live.id, live)


def translate_anthropic_entry(entry, provider_key="anthropic"):
    return _full(_t_anthropic(entry, provider_key))


def translate_ollama_entry(resp, **kw):
    return _full(_t_ollama(resp, **kw))


def translate_openai_entry(entry, provider_key="openai"):
    return _full(_t_openai(entry, provider_key))


class TestModelInfoShape:
    """The ModelInfo dataclass has the documented fields and defaults."""

    def test_all_capability_fields_default_to_false(self):
        info = ModelInfo(id="x", provider="test")
        for key in CAPABILITY_FIELDS:
            assert info.capabilities[key] is False

    def test_explicit_capabilities_preserved(self):
        info = ModelInfo(
            id="x", provider="test",
            capabilities={"vision": True, "thinking": True},
        )
        assert info.capabilities["vision"] is True
        assert info.capabilities["thinking"] is True
        # Other fields still default.
        assert info.capabilities["completion"] is False

    def test_to_dict_round_trip(self):
        info = ModelInfo(
            id="x", provider="test", display_name="Test",
            context_window=1000, max_output_tokens=500,
            capabilities={"vision": True},
        )
        d = info.to_dict()
        assert d["id"] == "x"
        assert d["provider"] == "test"
        assert d["display_name"] == "Test"
        assert d["context_window"] == 1000
        assert d["max_output_tokens"] == 500
        assert d["capabilities"]["vision"] is True


class TestAnthropicTranslation:
    """Anthropic /v1/models -> ModelInfo."""

    def test_basic_translation(self):
        entry = {
            "type": "model",
            "id": "claude-haiku-4-5-20251001",
            "display_name": "Claude Haiku 4.5",
            "max_input_tokens": 200000,
            "max_tokens": 64000,
            "capabilities": {
                "image_input": {"supported": True},
                "thinking": {"supported": True, "types": {}},
                "code_execution": {"supported": True},
            },
        }
        info = translate_anthropic_entry(entry)
        assert info.id == "claude-haiku-4-5-20251001"
        assert info.provider == "anthropic"
        assert info.family == "claude"
        assert info.display_name == "Claude Haiku 4.5"
        assert info.context_window == 200000
        assert info.max_output_tokens == 64000
        # Canonical capability flags.
        assert info.capabilities["vision"] is True
        assert info.capabilities["thinking"] is True
        assert info.capabilities["code_execution"] is True
        # Raw preserved.
        assert info.raw["id"] == "claude-haiku-4-5-20251001"

    def test_family_extraction(self):
        info = translate_anthropic_entry({"id": "claude-opus-4-8"})
        assert info.family == "claude"
        info = translate_anthropic_entry({"id": "claude"})
        assert info.family == "claude"
        # An id-less live entry is provider garbage: the translate
        # refuses typed (LLMKitMalformedResponseError) instead of
        # building ModelInfo(id="").
        with pytest.raises(LLMKitMalformedResponseError):
            translate_anthropic_entry({"id": ""})

    def test_empty_capabilities(self):
        """Anthropic chat models default to completion=True and
        structured_output=True (spec 105); other flags False.

        Structured outputs are GA across the 4.5+ line, so
        the bundled ``defaults`` carry ``structured_output: true``. A
        live API entry with an empty capabilities block resolves it
        via the ladder; explicit per-model ``false`` (claude-opus-4-1)
        still wins.
        """
        info = translate_anthropic_entry({"id": "claude-x"})
        # Chat models default to completion=True (all current Claude
        # models support chat). Structured output defaults to True.
        assert info.capabilities["completion"] is True
        assert info.capabilities["structured_output"] is True
        for key in CAPABILITY_FIELDS:
            if key in ("completion", "structured_output"):
                continue
            assert info.capabilities[key] is False

    def test_pdf_input_translates(self):
        info = translate_anthropic_entry({
            "id": "claude-x",
            "capabilities": {"pdf_input": {"supported": True}},
        })
        assert info.capabilities["pdf"] is True

    def test_structured_outputs_translates(self):
        info = translate_anthropic_entry({
            "id": "claude-x",
            "capabilities": {"structured_outputs": {"supported": True}},
        })
        assert info.capabilities["structured_output"] is True


class TestOllamaTranslation:
    """Ollama /api/show -> ModelInfo."""

    def test_basic_translation(self):
        response = {
            "model": "llama3.2",
            "details": {"family": "llama", "parameter_size": "3B"},
            "model_info": {
                "general.architecture": "llama",
                "llama.context_length": 4096,
            },
            "capabilities": ["completion"],
        }
        info = translate_ollama_entry(response)
        assert info.id == "llama3.2"
        assert info.provider == "ollama"
        assert info.family == "llama"
        assert info.context_window == 4096
        assert info.capabilities["completion"] is True
        assert info.capabilities["vision"] is False
        # The test face is the COMPOSED row (spec 050): the merge
        # consumes the verdict -- api_caps rides None, raw carries no
        # private verdict keys, native payload keys survive.
        assert info.api_caps is None
        assert info.api_caps_exhaustive is False
        assert "api_caps" not in info.raw
        assert "exhaustive" not in info.raw
        assert info.raw["model"] == "llama3.2"

    def test_vision_capability(self):
        response = {
            "model": "llava",
            "details": {"family": "llama"},
            "model_info": {"general.architecture": "llama", "llama.context_length": 4096},
            "capabilities": ["completion", "vision"],
        }
        info = translate_ollama_entry(response)
        assert info.capabilities["vision"] is True

    def test_embedding_capability(self):
        response = {
            "model": "nomic-embed-text",
            "details": {"family": "nomic-bert"},
            "model_info": {},
            "capabilities": ["embedding"],
        }
        info = translate_ollama_entry(response)
        assert info.capabilities["embedding"] is True
        # embedding-only models don't have completion by default,
        # so this should be False unless the API listed it.
        assert info.capabilities["completion"] is False

    def test_tools_translates_to_tool_use(self):
        response = {
            "model": "llama3.2",
            "details": {"family": "llama"},
            "model_info": {"general.architecture": "llama"},
            "capabilities": ["completion", "tools"],
        }
        info = translate_ollama_entry(response)
        assert info.capabilities["tool_use"] is True

    def test_thinking_capability(self):
        response = {
            "model": "kimi-k2.7",
            "details": {"family": "kimi-k2"},
            "model_info": {"general.architecture": "kimi-k2"},
            "capabilities": ["completion", "thinking", "tools"],
        }
        info = translate_ollama_entry(response)
        assert info.capabilities["thinking"] is True
        assert info.capabilities["tool_use"] is True
        assert info.capabilities["completion"] is True

    def test_missing_context_length(self):
        """If the architecture-specific key is missing, context_window is None."""
        response = {
            "model": "unknown-model",
            "details": {"family": "unknown"},
            "model_info": {"general.architecture": "unknown"},
            "capabilities": ["completion"],
        }
        info = translate_ollama_entry(response)
        assert info.context_window is None


class TestRenderCapabilities:
    """``render_capabilities`` is the consumer-facing render function.

    The CLI's /caps and any future consumer calls this with a
    ModelInfo. The output is provider-agnostic (the input is
    canonical).
    """

    def test_full_render(self):
        info = ModelInfo(
            id="claude-haiku-4-5-20251001",
            provider="anthropic",
            family="claude",
            display_name="Claude Haiku 4.5",
            context_window=200000,
            max_output_tokens=64000,
            capabilities={"completion": True, "vision": False, "thinking": True},
        )
        out = render_capabilities(info)
        assert "=== anthropic/claude-haiku-4-5-20251001 ===" in out
        assert "display name:     Claude Haiku 4.5" in out
        assert "family:           claude" in out
        assert "context window:   200,000" in out  # comma-formatted
        assert "max output:       64,000" in out
        # Capability block has the canonical field names.
        assert "completion" in out
        assert "vision" in out
        assert "thinking" in out
        # 'completion' and 'thinking' are supported; others are not.
        # Both 'supported' and 'not supported' appear in the output.
        assert "supported" in out
        assert "not supported" in out

    def test_minimal_render(self):
        """A ModelInfo with no metadata still produces sensible output."""
        info = ModelInfo(id="x", provider="test")
        out = render_capabilities(info)
        assert "=== test/x ===" in out
        # No display name, no token counts; just the header and caps.
        assert "display name" not in out
        assert "context window" not in out
        # The capabilities block is still there with all defaults.
        for key in CAPABILITY_FIELDS:
            assert key in out
            assert "not supported" in out  # all defaults are False

    def test_provider_agnostic(self):
        """Two ModelInfos with the same canonical shape produce similar output.

        The point: consumers should not be able to tell which
        provider produced the data just by reading the rendered
        output. (Display name, family, and context window may
        differ, but the format is the same.)
        """
        a = ModelInfo(
            id="claude-x", provider="anthropic", family="claude",
            display_name="Claude X", context_window=200000,
            capabilities={"completion": True, "vision": True},
        )
        b = ModelInfo(
            id="llama-x", provider="ollama", family="llama",
            display_name="Llama X", context_window=4096,
            capabilities={"completion": True, "vision": True},
        )
        a_out = render_capabilities(a)
        b_out = render_capabilities(b)
        # Same structural elements appear in both.
        for marker in ("===", "display name:", "family:", "context window:",
                       "capabilities:", "completion", "vision", "supported"):
            assert marker in a_out
            assert marker in b_out
        # Provider differences are visible (that's the point) but the
        # structure is the same.
        assert "anthropic/claude-x" in a_out
        assert "ollama/llama-x" in b_out


class TestOpenAITranslation:
    """OpenAI /v1/models -> ModelInfo.

    OpenAI's /v1/models payload is sparse (id, object, owned_by);
    we infer capabilities from the model id. Tests pin the
    inference rules.
    """

    def test_gpt4o_chat_with_vision(self):
        info = translate_openai_entry({"id": "gpt-4o-2024-08-06"})
        assert info.id == "gpt-4o-2024-08-06"
        assert info.provider == "openai"
        assert info.family == "gpt"
        # Chat + vision + tool_use + structured_output, no thinking.
        assert info.capabilities["completion"] is True
        assert info.capabilities["vision"] is True
        assert info.capabilities["tool_use"] is True
        assert info.capabilities["structured_output"] is True
        assert info.capabilities["thinking"] is False
        assert info.capabilities["embedding"] is False

    def test_empty_id_refused(self):
        # An id-less live entry is provider garbage: refuse typed,
        # the same law the anthropic translate enforces.
        with pytest.raises(LLMKitMalformedResponseError):
            translate_openai_entry({"id": ""})

    def test_gpt4_turbo_has_vision(self):
        info = translate_openai_entry({"id": "gpt-4-turbo-2024-04-09"})
        assert info.capabilities["vision"] is True
        assert info.capabilities["completion"] is True

    def test_gpt35_turbo_chat_no_vision(self):
        """gpt-3.5-turbo is a chat model without vision."""
        info = translate_openai_entry({"id": "gpt-3.5-turbo-0125"})
        assert info.capabilities["completion"] is True
        assert info.capabilities["vision"] is False

    def test_text_embedding_model(self):
        """text-embedding-* models are embedding-only."""
        info = translate_openai_entry({"id": "text-embedding-3-small"})
        assert info.capabilities["embedding"] is True
        # Embedding-only: completion is False.
        assert info.capabilities["completion"] is False
        assert info.family == "text"

    def test_o3_o4_family_has_tool_use(self):
        """o3 / o4 series DO support function calling (OpenAI docs)."""
        for mid in ("o3", "o3-mini", "o4-mini"):
            info = translate_openai_entry({"id": mid})
            assert info.capabilities["tool_use"] is True, mid
            assert info.capabilities["thinking"] is True, mid

    def test_whisper_audio_only(self):
        """whisper-1 is audio-only: no chat, no tools. The old overlay
        merge leaked completion/tool_use=True into audio-only models."""
        info = translate_openai_entry({"id": "whisper-1"})
        assert info.capabilities["audio_transcribe"] is True
        assert info.capabilities["completion"] is False
        assert info.capabilities["tool_use"] is False

    def test_tts_audio_only(self):
        info = translate_openai_entry({"id": "tts-1"})
        assert info.capabilities["audio_speak"] is True
        assert info.capabilities["completion"] is False
        assert info.capabilities["tool_use"] is False
    def test_dall_e_image_only(self):
        """dall-e-* is the /v1/images endpoint: no chat, no tools."""
        info = translate_openai_entry({"id": "dall-e-3"})
        assert info.capabilities["completion"] is False
        assert info.capabilities["tool_use"] is False

    def test_chatgpt_image_no_chat(self):
        info = translate_openai_entry({"id": "chatgpt-image-latest"})
        assert info.capabilities["completion"] is False
        assert info.capabilities["tool_use"] is False

    def test_gpt_realtime_no_tool_use(self):
        """gpt-realtime* is audio+chat, but the realtime API's function
        calling is not covered by the chat-completions tool_use flag."""
        info = translate_openai_entry({"id": "gpt-realtime"})
        assert info.capabilities["audio_transcribe"] is True
        assert info.capabilities["audio_speak"] is True
        assert info.capabilities["completion"] is True
        assert info.capabilities["tool_use"] is False
    def test_gpt_audio_has_tool_use(self):
        """gpt-audio-* is audio+chat with tool support."""
        info = translate_openai_entry({"id": "gpt-audio-mini"})
        assert info.capabilities["audio_transcribe"] is True
        assert info.capabilities["audio_speak"] is True
        assert info.capabilities["completion"] is True
        assert info.capabilities["tool_use"] is True
    def test_o10_boundary_not_o1(self):
        """o10-future must NOT match the o1 prefix (boundary rule); it is
        an unknown id and gets the generic chat default."""
        info = translate_openai_entry({"id": "o10-future"})
        assert info.capabilities.get("thinking") is not True
        assert info.capabilities["completion"] is True
        assert info.capabilities["tool_use"] is True

    def test_o3_reasoning_model_has_thinking(self):
        """o3 series also detected as reasoning models."""
        info = translate_openai_entry({"id": "o3-mini-2025-01-31"})
        assert info.capabilities["thinking"] is True

    def test_o4_reasoning_model_has_thinking(self):
        """o4 series also detected as reasoning models."""
        info = translate_openai_entry({"id": "o4-mini-2025-07-18"})
        assert info.capabilities["thinking"] is True

    def test_non_reasoning_o_model_not_detected(self):
        """Non-reasoning models with 'o' prefix should not be flagged.

        The detection must not match any single-token ``o*`` model
        name.
        """
        info = translate_openai_entry({"id": "openai-2026"})
        assert info.capabilities.get("thinking") is not True

    def test_o123_not_detected_as_reasoning(self):
        """o123-model should not match any known reasoning prefix."""
        info = translate_openai_entry({"id": "o123-special"})
        assert info.capabilities.get("thinking") is not True

    def test_family_extraction(self):
        info = translate_openai_entry({"id": "gpt-4o-2024-08-06"})
        assert info.family == "gpt"
        info = translate_openai_entry({"id": "text-embedding-3-large"})
        assert info.family == "text"
        info = translate_openai_entry({"id": "gpt"})
        assert info.family == "gpt"

    def test_context_window_known_model(self):
        """Known OpenAI model IDs get context_window from bundled JSON lookup."""
        info = translate_openai_entry({"id": "gpt-4o-2024-08-06"})
        assert info.context_window == 128000
        # The bundled row's live-probed output limit rides the listing too
        assert info.max_output_tokens == 16384

    def test_context_window_unknown_model_is_none(self):
        """Unknown OpenAI model IDs get context_window=None (no API exposure)."""
        info = translate_openai_entry({"id": "some-future-model-9999"})
        assert info.context_window is None
        assert info.max_output_tokens is None

    def test_raw_preserved(self):
        entry = {"id": "gpt-4o-2024-08-06", "owned_by": "openai", "created": 1727650928}
        info = _t_openai(entry)
        assert info.raw == entry
        assert info.api_caps == {}
        assert info.api_caps_exhaustive is False

    def test_id_table_overrides_audio_for_realtime(self):
        # F1: gpt-realtime* is an audio model. The id-inference
        # alone doesn't catch this; the id-table does.
        info = translate_openai_entry({"id": "gpt-realtime"})
        assert info.capabilities.get("audio_transcribe") is True
        assert info.capabilities.get("audio_speak") is True
        assert info.capabilities.get("completion") is True

    def test_id_table_overrides_audio_for_gpt_audio(self):
        info = translate_openai_entry({"id": "gpt-audio-mini"})
        assert info.capabilities.get("audio_transcribe") is True
        assert info.capabilities.get("audio_speak") is True

    def test_id_table_overrides_code_execution_for_gpt5(self):
        info = translate_openai_entry({"id": "gpt-5-codex"})
        assert info.capabilities.get("code_execution") is True

    def test_id_table_overrides_vision_for_chatgpt_image(self):
        info = translate_openai_entry({"id": "chatgpt-image-latest"})
        assert info.capabilities.get("vision") is True

    def test_unknown_id_uses_inference_only(self):
        # An id we haven't seen gets only the id-inference.
        info = translate_openai_entry({"id": "gpt-7-future"})
        # Falls through to the generic chat-inference path.
        assert info.capabilities.get("completion") is True
        # No audio/code_execution since not in the table; the
        # inference sets them to False (not True).
        assert info.capabilities.get("audio_transcribe") is False
        assert info.capabilities.get("audio_speak") is False
        assert info.capabilities.get("code_execution") is False


# ---------------------------------------------------------------------------
# Ollama ModelInfo id uses the same name fallback as the
# lookup key (dict.get does not fall back on '' / None)
# ---------------------------------------------------------------------------


class TestOllamaIdFallback:
    """The returned id/display_name must equal the raw_ollama_id that
    drove the capability/context lookups. The old code used
    ``show_response.get("model", show_response.get("name", ""))``, which
    returns '' (or None) when `model` is present-but-empty, producing a
    ModelInfo with id='' while lookups ran against a real name."""

    def test_model_empty_falls_back_to_name(self):
        info = translate_ollama_entry(
            {"model": "", "name": "llama3.2", "details": {}}
        )
        assert info.id == "llama3.2"
        assert info.display_name == "llama3.2"

    def test_model_none_falls_back_to_name(self):
        info = translate_ollama_entry(
            {"model": None, "name": "llava", "details": {}}
        )
        assert info.id == "llava"
        assert info.display_name == "llava"

    def test_model_missing_falls_back_to_name(self):
        info = translate_ollama_entry({"name": "mistral", "details": {}})
        assert info.id == "mistral"
        assert info.display_name == "mistral"


# ---------------------------------------------------------------------------
# translate functions plumb default_max_tokens
# ---------------------------------------------------------------------------


class TestTranslateDefaultMaxTokens:
    """The translate functions used to read only lookup_context_window
    and never ModelInfo.default_max_tokens, so list_models_full
    reported None everywhere. Now all three plumb it through."""

    def test_translated_rows_carry_no_placeholder_cap(self):
        """The bundle holds no uniform placeholder: the cap resolves (bundle > calculated >
        fallthrough) in llmkit.model_info, so a translated bundled row has no explicit value."""
        from llmkit.models import translate_anthropic_entry, translate_openai_entry
        assert translate_openai_entry({"id": "gpt-5.6-sol", "object": "model"}).default_max_tokens is None
        assert translate_anthropic_entry({"id": "claude-opus-4-8"}).default_max_tokens is None

    def test_openai_entry_unknown_model_stays_none(self):
        from llmkit.models import translate_openai_entry
        info = translate_openai_entry({"id": "totally-unknown-xyz", "object": "model"})
        assert info.default_max_tokens is None

    def test_ollama_tagged_id_falls_back_to_base_name(self):
        """The bundled keys are base names (no tag), but
        /api/show hands back the full tagged name. The exact lookup
        missed every tagged model, dropping context_window +
        default_max_tokens. The translate must try the tag-stripped
        base when the exact id is absent."""
        from llmkit.model_info import get_lookup
        translate_ollama_entry = _full_ollama
        lookup = get_lookup("ollama")
        snap = lookup._ensure_loaded()
        cache = snap.cache
        base = next(iter(cache), None)
        assert base is not None, "ollama data file is empty"
        tagged = f"{base}:latest"
        assert tagged not in cache  # pre-condition: only the base is keyed
        info = translate_ollama_entry({"model": tagged, "details": {}})
        assert info.context_window == cache[base].context_window
        assert info.default_max_tokens == cache[base].default_max_tokens


class TestOllamaStaticCapabilityPath:
    """The bundled data file used to have ZERO
    caps_prefixes rows and no per-model capabilities blocks, so the
    static capability path returned defaults:{completion:true} for
    every id -- embedding/audio models misclassified as chat-capable.
    The data now carries complete caps_prefixes rows; these invariants
    guard against a regression to the empty-data state."""

    def test_embedding_model_is_not_completion_capable(self):
        from llmkit.model_info import get_lookup, _reset_lookups

        _reset_lookups()
        try:
            lk = get_lookup("ollama")
            caps = lk.capabilities_for("nomic-embed-text:latest")
            assert caps["embedding"] is True
            assert caps["completion"] is False
        finally:
            _reset_lookups()

    def test_chat_model_carries_family_capabilities(self):
        from llmkit.model_info import get_lookup, _reset_lookups

        _reset_lookups()
        try:
            lk = get_lookup("ollama")
            caps = lk.capabilities_for("qwen3.8:27b-mtp-bf16")
            assert caps["completion"] is True
            assert caps["vision"] is True
            assert caps["tool_use"] is True
            assert caps["thinking"] is True
        finally:
            _reset_lookups()

    def test_capped_prefixes_rows_exist(self):
        """The static path is only as good as its rows. A regression to
        an empty data file (zero caps_prefixes) would silently
        collapse every id back to the defaults -- assert the rows are
        present and cover both an embedding family and a chat family."""
        from llmkit.model_info import get_lookup, _reset_lookups

        _reset_lookups()
        try:
            rows = get_lookup("ollama")._ensure_loaded() and get_lookup("ollama")._family_rows
            prefixes = {r.id for r in rows}
            assert "nomic-embed-text" in prefixes
            assert "qwen3.8" in prefixes
            assert len(rows) >= 10, f"families shrank to {len(rows)} rows"
        finally:
            _reset_lookups()


# ---------------------------------------------------------------------------
# claude-haiku-5-5 has a dedicated bundled row (1M context /
# 128K max output, live /v1/models receipt): without it the model
# runs at the unknown-model general-case fallback, 16x below its
# real cap.
# ---------------------------------------------------------------------------


class TestHaiku55Row:
    def test_haiku_5_5_row_exists_with_real_limits(self):
        from llmkit.model_info import get_lookup
        caps = get_lookup("anthropic").capabilities_for("claude-haiku-5-5")
        assert caps.get("tool_use") is True, "native channel live on 5-5"
        assert caps.get("thinking") is True, "adaptive thinking declared"
        snap = get_lookup("anthropic")._ensure_loaded()
        info = snap.cache.get("claude-haiku-5-5")
        assert info is not None, "the row exists"
        assert info.context_window == 1048576, "1M context (live API receipt)"
