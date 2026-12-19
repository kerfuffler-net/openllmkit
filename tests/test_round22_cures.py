"""Pins for the finder-22 wave (rc55): every contract the wave's
cures landed, exercised against the live code. Cheap, self-contained;
no optional-dependency faces (the onnx runtime + piper config faces
ride the r23 battery lane)."""

from contextlib import contextmanager

import httpx
import pytest

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitMalformedResponseError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.messages import Message, Role
from llmkit.types import TokenUsage


MSGS = [Message(Role.USER, "hi")]


# -- the accumulated() token-count shape law ------------------------------

def test_accumulated_refuses_non_int_token_counts():
    tu = TokenUsage()
    for bad in ({"input_tokens": "100"}, {"output_tokens": "5"},
                {"input_tokens": True}):
        with pytest.raises(LLMKitRequestError):
            tu.accumulated("m", bad, None)


def test_accumulated_valid_counts_ride_with_cost():
    tu = TokenUsage(unpriced_calls=1)
    out = tu.accumulated("m", {"input_tokens": 3, "output_tokens": 4}, 0.5)
    assert out.by_model["m"] == (3, 4, 0.5)
    assert out.unpriced_calls == 1  # a priced call is not an unpriced one


# -- the schema cap's non-finite refusal ----------------------------------

def test_schema_cap_refuses_non_finite_minimum():
    from llmkit.types import canonicalize_format_schema
    body = {"type": "object", "properties": {
        "x": {"type": "number", "minimum": float("nan")}}}
    with pytest.raises(LLMKitRequestError):
        canonicalize_format_schema(body)
    ok = canonicalize_format_schema({"type": "object", "properties": {
        "x": {"type": "number", "minimum": 0.5}}})
    assert ok is not None


# -- the cleartext gate's vllm EMPTY sentinel -----------------------------

def test_cleartext_gate_treats_empty_as_a_plain_placeholder():
    from llmkit.security import _refuse_cleartext
    # The design law (test_cleartext_hostname): the vLLM sentinel is
    # no magic escape -- it rides the guard like any placeholder.
    with pytest.raises(LLMKitConfigurationError):
        _refuse_cleartext(
            "http://10.0.0.9:8000", "EMPTY", allow_insecure_http=False)
    # no key -> nothing at stake
    _refuse_cleartext(
        "http://10.0.0.9:8000", None, allow_insecure_http=False)
    # loopback -> untouched
    _refuse_cleartext(
        "http://127.0.0.1:8000", "EMPTY", allow_insecure_http=False)


def test_cleartext_gate_still_refuses_real_keys_over_http():
    from llmkit.security import _refuse_cleartext
    with pytest.raises(LLMKitConfigurationError):
        _refuse_cleartext(
            "http://10.0.0.9:8000", "sk-real", allow_insecure_http=False)


# -- the stream template's error-body fallback arm ------------------------

def test_stream_template_maps_a_read_fault_to_the_placeholder_body():
    from llmkit.stream_lifecycle import StreamLifecycle
    from llmkit.stream_template import StreamHooks, stream_template

    class FaultyBody:
        status_code = 500
        request = httpx.Request("POST", "http://x/")

        def iter_bytes(self):
            yield b"partial-head"
            raise httpx.ReadError("mid-read fault")

    mapped = []

    @contextmanager
    def open_stream():
        yield FaultyBody()

    def http_error(r):
        mapped.append(r)
        return LLMKitProviderError("p", r.status_code, "read fault mapped")

    hooks = StreamHooks(
        open_stream=open_stream,
        http_error=http_error,
        events=lambda r: iter(()),
        step_fn=lambda e: (),
        stop_after=lambda: False,
        lifecycle=StreamLifecycle("p"),
        final_chunk_fn=lambda: None,
    )
    with pytest.raises(LLMKitProviderError):
        list(stream_template(provider_key="p", method="complete_stream",
                             messages=MSGS,
                             hooks=hooks))
    # The mapper received the bodyless placeholder: the known status
    # rides, the unreadable body does not leak the stream's remainder.
    assert mapped[0].status_code == 500
    assert mapped[0].content == b""


# -- the SSE parser's RecursionError face ---------------------------------

def test_sse_parser_types_recursion_error(monkeypatch):
    from llmkit import stream_pump

    def boom(_s):
        raise RecursionError("pathological nesting")

    monkeypatch.setattr(stream_pump.json, "loads", boom)
    with pytest.raises(LLMKitMalformedResponseError):
        stream_pump._parse_sse_event(None, ['{"a": 1}'], provider_key="p")


# -- the bundled loader's RecursionError face -----------------------------

def test_model_info_loader_types_recursion_error(monkeypatch):
    from llmkit import model_info

    # A bundle that EXISTS but is corrupt is a broken install: the
    # loader's typed arm catches the read family (RecursionError
    # rides JSONDecodeError's tuple). The absent face is the
    # stub-declared warn-once degrade (a different contract).
    lookup = model_info.ModelInfoLookup("openai")

    def fake_read(self, *a, **k):
        return "[not-json-at-all]"

    def boom(_s):
        raise RecursionError("pathological nesting")

    monkeypatch.setattr(model_info.Path, "read_text", fake_read)
    monkeypatch.setattr(model_info.json, "loads", boom)
    with pytest.raises(LLMKitConfigurationError):
        lookup._ensure_loaded()


def test_consumer_loader_types_recursion_error(monkeypatch):
    from llmkit.model_resolve import ConsumerModelData

    def boom(_s):
        raise RecursionError("pathological nesting")

    monkeypatch.setattr(
        "llmkit.model_resolve.json.loads", boom)

    with pytest.raises(LLMKitConfigurationError):
        ConsumerModelData("mock", "/tmp/pinprobe-consumer.json")


# -- the choices envelope guards ------------------------------------------

def test_openai_choices_non_list_refused():
    from llmkit.providers.openai.convert import _openai_response_to_chat
    with pytest.raises(LLMKitMalformedResponseError):
        _openai_response_to_chat("openai", "m", {"choices": {"a": 1}})


def test_openai_choices_non_dict_entry_refused():
    from llmkit.providers.openai.convert import _openai_response_to_chat
    with pytest.raises(LLMKitMalformedResponseError):
        _openai_response_to_chat("openai", "m", {"choices": ["oops"]})


# -- the block converter's taxonomy face ----------------------------------

def test_block_to_openai_refuses_unsupported_block_typed():
    from llmkit.providers.openai.convert import _block_to_openai
    with pytest.raises(LLMKitRequestError):
        _block_to_openai(object())


# -- exact_tokens' caller-input face --------------------------------------

def test_openai_exact_tokens_refuses_non_string_typed():
    from llmkit.providers.openai.provider import OpenAIProvider
    probe = object.__new__(OpenAIProvider)
    with pytest.raises(LLMKitRequestError):
        probe.exact_tokens(123)


# -- the gemini listing translator ----------------------------------------

def test_gemini_entry_shapes():
    from llmkit.providers.gemini.models import translate_gemini_entry
    with pytest.raises(LLMKitProviderError):
        translate_gemini_entry("oops", provider_key="gemini")
    with pytest.raises(LLMKitProviderError):
        translate_gemini_entry({"name": 5}, provider_key="gemini")
    # Tuned entries carry the tuned namespace: translated to None,
    # dropped at the listing site.
    assert translate_gemini_entry(
        {"name": "tunedModels/abc"}, provider_key="gemini") is None
    row = translate_gemini_entry(
        {"name": "models/gemini-3.6-flash",
         "supportedGenerationMethods": ["generateContent"],
         "inputTokenLimit": 1000, "outputTokenLimit": 900},
        provider_key="gemini")
    assert row is not None
    assert row.id == "gemini-3.6-flash"


# -- the anthropic converter's shape guards -------------------------------

def test_anthropic_fold_refuses_bool_counts():
    from llmkit.providers.anthropic.convert import _fold_input_tokens
    with pytest.raises(LLMKitMalformedResponseError):
        _fold_input_tokens(
            {"input_tokens": 1, "cache_read_input_tokens": True})


def test_anthropic_nonstream_shape_guards():
    from llmkit.providers.anthropic.convert import _anthropic_response_to_chat
    with pytest.raises(LLMKitProviderError):
        _anthropic_response_to_chat("anthropic", "m", {"content": "oops"})
    with pytest.raises(LLMKitProviderError):
        _anthropic_response_to_chat(
            "anthropic", "m", {"content": [], "usage": "oops"})
    ok = _anthropic_response_to_chat(
        "anthropic", "m",
        {"content": [{"type": "text", "text": "hi"}],
         "usage": {"input_tokens": 3, "output_tokens": 4}})
    assert ok.usage["input_tokens"] == 3


# -- the mock knobs' bool faces -------------------------------------------

def test_mock_embed_dim_refuses_bool():
    from llmkit.providers.mock.provider import MockLLMProvider
    with pytest.raises(LLMKitConfigurationError):
        MockLLMProvider(embed_dim=True)


def test_mock_fail_next_n_refuses_bool():
    from llmkit.providers.mock.provider import MockLLMProvider
    p = MockLLMProvider()
    with pytest.raises(LLMKitConfigurationError):
        p.fail_next_n(RuntimeError("x"), True)


# -- the ollama tags element guard ----------------------------------------

def test_ollama_tags_refuses_scalar_entries():
    from llmkit.providers.ollama.provider import OllamaProvider
    probe = object.__new__(OllamaProvider)
    probe.provider_key = "ollama"
    with pytest.raises(LLMKitProviderError):
        probe._tags_models_field({"models": ["a", {"name": "b"}]})
    assert probe._tags_models_field(
        {"models": [{"name": "b"}]}) == [{"name": "b"}]


# -- the reasoning block guard --------------------------------------------

def test_reasoning_block_shape_guard():
    import llmkit.model_resolve as mr
    import llmkit.reasoning as rs

    def fake_block(provider):
        return "oops"

    saved = mr.reasoning_block
    mr.reasoning_block = fake_block
    try:
        with pytest.raises(LLMKitConfigurationError):
            rs._profile_for("mock", "mock/m", None)
    finally:
        mr.reasoning_block = saved
