"""Pins for the phase-2 iteration-4 review-cure faces: the userinfo
credential face in the cleartext guard, the bounded error-read header
carry, the ollama and gemini listing id laws, the gemini streaming
malformed-class swaps and the content-container gates on both parse
paths, the tool_choice empty-name refusal, the anthropic output_config
reservation, the openai reasoning-era stop refusals, the onnx
relative-path typing + list-member bool guard + tokenizer-cache lock,
the engine speak-knob gate and the provider_data wire-size count, and
the messages system-turn text law with the explicit exception chain."""
import json
import threading
from types import SimpleNamespace

import pytest

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitMalformedResponseError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.messages import Message, Role, ToolUseBlock


# -- security: URL-embedded credentials are credentialed calls ----------

def test_cleartext_userinfo_https_rides():
    from llmkit.security import _refuse_cleartext
    _refuse_cleartext(
        "https://user:pass@api.example.com/v1", None,
        allow_insecure_http=False,
    )


def test_cleartext_userinfo_bumps_scheme_law():
    from llmkit.security import _refuse_cleartext
    with pytest.raises(LLMKitConfigurationError, match="not a valid LLM API scheme"):
        _refuse_cleartext(
            "ftp://user:pass@attacker.example/api", None,
            allow_insecure_http=False,
        )


def test_cleartext_userinfo_bumps_cleartext_law():
    from llmkit.security import _refuse_cleartext
    with pytest.raises(LLMKitConfigurationError, match="cleartext"):
        _refuse_cleartext(
            "http://user:pass@attacker.example/api", None,
            allow_insecure_http=False,
        )


def test_cleartext_userinfo_flag_relaxes_cleartext_only():
    from llmkit.security import _refuse_cleartext
    _refuse_cleartext(
        "http://user:pass@attacker.example/api", None,
        allow_insecure_http=True,
    )
    with pytest.raises(LLMKitConfigurationError, match="not a valid LLM API scheme"):
        _refuse_cleartext(
            "ftp://user:pass@attacker.example/api", None,
            allow_insecure_http=True,
        )


def test_cleartext_userinfo_loopback_rides():
    from llmkit.security import _refuse_cleartext
    _refuse_cleartext(
        "http://user:pass@localhost:8000", None,
        allow_insecure_http=False,
    )


def test_cleartext_no_credential_face_unchanged():
    from llmkit.security import _refuse_cleartext
    _refuse_cleartext(
        "ftp://plain.example/api", None,
        allow_insecure_http=False,
    )


# -- transport: the bounded error rebuild carries the diagnostic headers

def test_bounded_error_rebuild_carries_headers_drops_body_length():
    import httpx
    from llmkit.transport import ProviderTransport

    t = ProviderTransport.__new__(ProviderTransport)
    body = b"oops body"
    source = httpx.Response(
        429,
        headers={
            "retry-after": "7",
            "x-ratelimit-remaining": "3",
            "content-length": "999999",  # a LIE about the bounded body
        },
        content=body,
        request=httpx.Request("POST", "http://x/y"),
    )
    rebuilt = t._bounded_error_read(source)
    assert rebuilt.status_code == 429
    assert rebuilt.headers["retry-after"] == "7"
    assert rebuilt.headers["x-ratelimit-remaining"] == "3"
    # The stale content-length is dropped; httpx rebuilds it fresh.
    assert rebuilt.headers["content-length"] == str(len(rebuilt.content))
    assert rebuilt.content == body
    assert rebuilt.request is source.request


def test_error_headers_drops_body_length_and_content_encoding():
    # The bounded rebuild's body is already-decoded bytes: _error_headers
    # drops both faces so the rebuilt response never re-decodes. Pinned
    # on the header mapping face (no body to decode); the live wire path
    # is the battery's, where the vendor-encoded 400 returned typed.
    import httpx

    from types import SimpleNamespace

    from llmkit.transport import ProviderTransport

    resp = SimpleNamespace(headers=httpx.Headers({
        "retry-after": "7",
        "content-encoding": "br",
        "content-length": "999999",
    }))
    h = ProviderTransport._error_headers(resp)
    assert h == {"retry-after": "7"}


def test_bounded_error_aread_twin_carries_headers_drops_body_length():
    import asyncio

    import httpx
    from llmkit.transport import ProviderTransport

    t = ProviderTransport.__new__(ProviderTransport)

    body = b"boom body"

    async def run():
        source = httpx.Response(
            429,
            headers={"retry-after": "3", "content-length": "999999"},
            content=body,
            request=httpx.Request("POST", "http://x/y"),
        )
        return await t._bounded_error_aread(source)

    rebuilt = asyncio.run(run())
    assert rebuilt.headers["retry-after"] == "3"
    assert rebuilt.headers["content-length"] == str(len(rebuilt.content))
    assert rebuilt.content == body


# -- models: the ollama show id is a string or the row refuses ----------

def test_ollama_show_refuses_non_string_model_field():
    from llmkit.models import translate_ollama_entry
    with pytest.raises(LLMKitMalformedResponseError, match="not a string"):
        translate_ollama_entry({"model": {"rogue": 1}})


def test_ollama_show_absent_id_still_refuses():
    from llmkit.models import translate_ollama_entry
    with pytest.raises(LLMKitMalformedResponseError, match="carries neither"):
        translate_ollama_entry({})


# -- gemini listing: an empty id is no id -------------------------------

def test_gemini_listing_refuses_empty_id_after_strip():
    from llmkit.providers.gemini.models import translate_gemini_entry
    with pytest.raises(LLMKitProviderError, match="empty after the 'models/'"):
        translate_gemini_entry({"name": "models/"})


def test_gemini_listing_refuses_missing_name():
    from llmkit.providers.gemini.models import translate_gemini_entry
    with pytest.raises(LLMKitProviderError, match="empty"):
        translate_gemini_entry({"name": ""})


# -- gemini parse: the malformed class owns both paths' malformed faces --

def test_gemini_stream_refuses_non_dict_chunk_typed():
    from llmkit.providers.gemini.parse import _handle_gemini_sse_event
    with pytest.raises(LLMKitProviderError, match="not an object"):
        _handle_gemini_sse_event("junk")


def test_gemini_stream_refuses_non_list_candidates_typed():
    from llmkit.providers.gemini.parse import _handle_gemini_sse_event
    with pytest.raises(LLMKitProviderError, match="not a list"):
        _handle_gemini_sse_event({"candidates": 42})


def test_gemini_stream_refuses_non_dict_candidate_typed():
    from llmkit.providers.gemini.parse import _handle_gemini_sse_event
    with pytest.raises(LLMKitProviderError, match="not an object"):
        _handle_gemini_sse_event({"candidates": ["junk"]})


def test_gemini_stream_refuses_non_dict_content_container():
    from llmkit.providers.gemini.parse import _handle_gemini_sse_event
    with pytest.raises(LLMKitProviderError, match="content"):
        _handle_gemini_sse_event(
            {"candidates": [{"finishReason": "STOP", "content": 7}]}
        )


def test_gemini_stream_refuses_non_dict_part_element():
    from llmkit.providers.gemini.parse import _handle_gemini_sse_event
    with pytest.raises(LLMKitProviderError, match="parts element"):
        _handle_gemini_sse_event(
            {"candidates": [{"finishReason": "STOP", "content": {"parts": ["junk"]}}]}
        )


def test_gemini_nonstream_refuses_non_dict_content_container():
    from llmkit.providers.gemini.parse import _parse_response
    with pytest.raises(LLMKitProviderError, match="content"):
        _parse_response(
            "gemini", "m",
            {"candidates": [{"finishReason": "STOP", "content": 42}]},
        )


# -- gemini tool_choice: an empty forced-function name refuses ----------

def test_gemini_tool_choice_empty_name_refuses():
    from llmkit.providers.gemini.convert import _tool_choice_to_gemini
    for blank in ("", "   "):
        with pytest.raises(LLMKitRequestError, match="empty tool name"):
            _tool_choice_to_gemini(blank)


def test_gemini_tool_choice_named_str_rides():
    from llmkit.providers.gemini.convert import _tool_choice_to_gemini
    wire = _tool_choice_to_gemini("search")
    assert wire["functionCallingConfig"]["allowedFunctionNames"] == ["search"]


# -- anthropic: output_config is builder-owned --------------------------

def test_anthropic_options_output_config_reserved():
    from llmkit.providers.anthropic.convert import _build_chat_payload
    with pytest.raises(LLMKitRequestError, match="reserved"):
        _build_chat_payload(
            "claude-3-5-sonnet", [Message(Role.USER, "hi")],
            options={"output_config": {"x": 1}},
        )


# -- openai: the reasoning-era stop faces (the typed era refusal
#    on both doors) ------------------------------------------------------

def _reasoning_row():
    return SimpleNamespace(reasoning_model=True)


def test_openai_reasoning_stop_refuses_typed():
    from llmkit.providers.openai.convert import _build_payload
    with pytest.raises(LLMKitRequestError, match="reasoning era"):
        _build_payload(
            "gpt-5", [Message(Role.USER, "hi")], stream=True,
            stop=["until"], model_info=_reasoning_row(),
        )


def test_openai_reasoning_options_twin_stop_refuses_typed():
    from llmkit.providers.openai.convert import (
        OPENAI_PROFILE,
        _validate_options,
    )
    with pytest.raises(LLMKitRequestError, match="reasoning era"):
        _validate_options(
            {"stop": ["until"]}, model="gpt-5",
            model_info=_reasoning_row(), profile=OPENAI_PROFILE,
        )


def test_openai_nonreasoning_stop_rides_silent():
    from llmkit.providers.openai.convert import _validate_options
    opts = _validate_options(
        {"stop": ["until"]}, model="m",
        model_info=SimpleNamespace(reasoning_model=False),
    )
    assert opts["stop"] == ["until"]


# -- onnx: task_config relative paths are typed data --------------------

def test_onnx_rel_cfg_non_string_refuses():
    from llmkit.providers.onnx.embed_io import _require_rel_cfg
    with pytest.raises(LLMKitConfigurationError, match="must be a string"):
        _require_rel_cfg({"encoder": 3}, "encoder", "transcription", "m")
    assert _require_rel_cfg({"encoder": "a/b"}, "encoder", "t", "m") == "a/b"
    assert _require_rel_cfg({}, "encoder", "t", "m") == ""


def test_onnx_io_param_list_bool_refused_without_float():
    from llmkit.providers.onnx.embed_io import _require_param
    with pytest.raises(LLMKitConfigurationError, match="got bool"):
        _require_param({"ids": [True, 2]}, "ids", list, "t", of=(int,))
    assert _require_param({"ids": [1, 2]}, "ids", list, "t", of=(int,)) == [1, 2]


def test_onnx_tokenizer_cache_lock_lives():
    import llmkit.providers.onnx.embed_io as embed_io
    assert isinstance(embed_io._TOKENIZER_LOCK, type(threading.Lock()))


def test_onnx_tokenizer_cache_double_load_builds_once(monkeypatch):
    tokenizers = pytest.importorskip("tokenizers")
    import llmkit.providers.onnx.embed_io as embed_io

    embed_io._TOKENIZER_CACHE.clear()
    built = []

    class _FakeTok:
        pass

    def fake_from_file(path):
        built.append(path)
        return _FakeTok()

    monkeypatch.setattr(tokenizers.Tokenizer, "from_file", fake_from_file)

    barrier = threading.Barrier(2)
    results = []

    def worker():
        barrier.wait()
        results.append(embed_io._load_tokenizer("/tmp/pin-tokenizer.json"))

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 2
    assert results[0] is results[1]
    assert len(built) == 1
    embed_io._TOKENIZER_CACHE.clear()


# -- engine: the wire-riding provider_data counts, the knobs are floats -

def test_message_cap_counts_provider_data():
    from llmkit.client_engine import _message_size
    base_block = ToolUseBlock(
        id="t", name="f", input={"a": "x" * 10}, provider_data=None,
    )
    with_block = ToolUseBlock(
        id="t", name="f", input={"a": "x" * 10},
        provider_data={"b": "y" * 10},
    )
    base = _message_size(SimpleNamespace(content=[base_block]))
    counted = _message_size(SimpleNamespace(content=[with_block]))
    extra = json.dumps({"b": "y" * 10})
    assert counted == base + len(extra)


def test_speak_knobs_numeric_law():
    from llmkit.client_engine import _SpeakOp, _speak_options

    def op(**kw):
        return _SpeakOp(model="m", text="hi", **kw)

    with pytest.raises(LLMKitRequestError, match="must be a float"):
        _speak_options(op(speed="fast"))
    with pytest.raises(LLMKitRequestError, match="must be a float"):
        _speak_options(op(volume=True))
    # A whole number is a legal float: int-not-bool rides the numeric law.
    assert _speak_options(op(speed=1, volume=0.5)) == {
        "speed": 1, "volume": 0.5,
    }
    assert _speak_options(op(speed=1.0, volume=0.5)) == {
        "speed": 1.0, "volume": 0.5,
    }


# -- messages: the system slot is text-only; the boundary chains ----------

def test_system_turn_refuses_non_text_blocks():
    from llmkit.messages import ImageBlock, validate_messages
    # ImageBlock pins the new arm: ToolUseBlock/ToolResultBlock in a
    # SYSTEM turn already refuse at the pre-existing negative loop
    # ("only valid in Role.ASSISTANT/TOOL"), so the system gate's own
    # text-only law surfaces through the next block type.
    bad = Message(Role.SYSTEM, [ImageBlock(b"png-bytes")])
    with pytest.raises(LLMKitRequestError, match="TextBlock"):
        validate_messages([Message(Role.USER, "hi"), bad])


def test_message_boundary_error_chains_original():
    from llmkit.messages import validate_messages
    bad = Message(Role.USER, [object()])
    with pytest.raises(LLMKitRequestError) as caught:
        validate_messages([bad])
    assert caught.value.__cause__ is not None
