"""Mirror tests for the wire-garbage typed-refusal laws.

The malformed shapes here are provider garbage on the wire, and
the refusal must be typed (malformed payload / malformed envelope /
provider error per module law), never a raw TypeError or
AttributeError.
"""
from __future__ import annotations

import httpx
import pytest

from llmkit.errors import (
    LLMKitMalformedResponseError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
)
from llmkit.model_info import ModelInfo
from llmkit.models import translate_anthropic_entry, translate_openai_entry
from llmkit.output_cap import calc_output_cap, output_cap_for
from llmkit.providers.anthropic.provider import AnthropicProvider
from llmkit.providers.anthropic.sse import (
    _new_anthropic_stream_state,
    _process_anthropic_stream_event,
)
from llmkit.providers.gemini.parse import _handle_gemini_sse_event
from llmkit.providers.openai.sse import (
    _accumulate_tool_call_delta,
    _new_openai_stream_state,
    _process_openai_stream_line,
)
from llmkit.providers.vllm.provider import VllmProvider
from llmkit.stream_pump import _parse_sse_event


def test_translate_anthropic_non_dict_entry_refuses():
    with pytest.raises(LLMKitMalformedResponseError):
        translate_anthropic_entry("kaboom")


def test_translate_openai_non_dict_entry_refuses():
    with pytest.raises(LLMKitMalformedResponseError):
        translate_openai_entry("kaboom")


def test_anthropic_list_models_nil_data_reads_empty():
    """A present-but-null listing container reads as empty."""
    import respx

    with respx.mock() as mock:
        mock.get("https://api.anthropic.com/v1/models").respond(
            200, json={"data": None, "has_more": False}
        )
        ap = AnthropicProvider(api_key="test-key")
        infos = ap.list_models_full()
    assert infos == []


def test_anthropic_list_models_garbage_entry_refuses():
    """A bare-string entry inside a valid container refuses typed."""
    import respx

    with respx.mock() as mock:
        mock.get("https://api.anthropic.com/v1/models").respond(
            200, json={"data": ["kaboom"], "has_more": False}
        )
        ap = AnthropicProvider(api_key="test-key")
        with pytest.raises(LLMKitMalformedResponseError):
            ap.list_models_full()


def test_vllm_list_models_nil_data_reads_empty():
    import respx

    with respx.mock() as mock:
        mock.get("http://vllm-box:8000/v1/models").respond(
            200, json={"data": None, "object": "list"}
        )
        vp = VllmProvider(
            api_key="EMPTY", base_url="http://vllm-box:8000",
            allow_insecure_http=True,
        )
        infos = vp.list_models_full()
    assert infos == []


def test_anthropic_error_mapper_options_none_reads_absent():
    """An explicit-None options row reads as absent inside the
    sampling-rejection branch: `p in opts` must never TypeError."""
    ap = AnthropicProvider(api_key="test-key")
    resp = httpx.Response(
        400,
        json={"error": {"message": "`temperature` is deprecated "
                                   "for this model"}},
    )
    err = ap._http_error(resp, context={"options": None})
    assert isinstance(err, LLMKitNotSupportedError)
    assert err.capability == "temperature"


def test_anthropic_sse_non_dict_payload_refuses():
    state = _new_anthropic_stream_state("anthropic")
    chunks = _process_anthropic_stream_event(
        "content_block_start", "kaboom",
        state=state, partialjson_module=None, provider_key="anthropic",
    )
    with pytest.raises(LLMKitProviderError):
        list(chunks)


def test_gemini_stream_chunk_non_dict_refuses():
    with pytest.raises(LLMKitProviderError):
        _handle_gemini_sse_event("kaboom")


def test_openai_stream_choice_non_dict_refuses():
    state = _new_openai_stream_state("openai")
    chunks = _process_openai_stream_line(
        {"choices": ["kaboom"],
         "object": "chat.completion.chunk"},
        state=state, partialjson_module=None, provider_key="openai",
    )
    with pytest.raises(LLMKitMalformedResponseError):
        list(chunks)


def test_openai_tool_call_delta_non_object_refuses():
    with pytest.raises(LLMKitMalformedResponseError):
        _accumulate_tool_call_delta({}, "kaboom")


def test_parse_sse_event_whitespace_buffer_is_no_dispatch():
    # A whitespace-only data buffer is the SSE spec's empty-data
    # event face: nothing to dispatch, never a malformed-JSON raise.
    assert _parse_sse_event(None, ["\n"]) is None


def test_calc_output_cap_negative_window_is_none():
    # A negative window is the unknown-shaped None face, never a
    # negative cap dragged under zero by the half-window clamp.
    assert calc_output_cap(-100) is None
    assert calc_output_cap(-1, thinking=True) is None


def test_translate_ollama_non_dict_body_refuses():
    from llmkit.models import translate_ollama_entry

    with pytest.raises(LLMKitMalformedResponseError):
        translate_ollama_entry("kaboom")


def test_vllm_list_models_garbage_entry_refuses():
    import respx

    with respx.mock() as mock:
        mock.get("http://vllm-box:8000/v1/models").respond(
            200, json={"data": ["kaboom"], "object": "list"}
        )
        vp = VllmProvider(
            api_key="EMPTY", base_url="http://vllm-box:8000",
            allow_insecure_http=True,
        )
        with pytest.raises(LLMKitMalformedResponseError):
            vp.list_models_full()


def test_openai_stream_non_object_frame_refuses():
    # The framing owns the frame-envelope face: a valid-JSON non-object
    # data buffer refuses at the dispatch (_parse_sse_event).
    with pytest.raises(LLMKitMalformedResponseError, match="not a JSON object"):
        _parse_sse_event(None, ['["kaboom"]'], "openai")


def test_openai_stream_non_list_choices_refuses():
    state = _new_openai_stream_state("openai")
    chunks = _process_openai_stream_line(
        {"choices": {"0": "kaboom"}},
        state=state, partialjson_module=None, provider_key="openai",
    )
    with pytest.raises(LLMKitMalformedResponseError):
        list(chunks)


def test_anthropic_list_models_non_list_container_refuses():
    import respx

    with respx.mock() as mock:
        mock.get("https://api.anthropic.com/v1/models").respond(
            200, json={"data": {"oops": True}, "has_more": False}
        )
        ap = AnthropicProvider(api_key="test-key")
        with pytest.raises(LLMKitProviderError):
            ap.list_models_full()


def test_vllm_list_models_non_list_container_refuses():
    import respx

    with respx.mock() as mock:
        mock.get("http://vllm-box:8000/v1/models").respond(
            200, json={"data": {"oops": True}, "object": "list"}
        )
        vp = VllmProvider(
            api_key="EMPTY", base_url="http://vllm-box:8000",
            allow_insecure_http=True,
        )
        with pytest.raises(LLMKitProviderError):
            vp.list_models_full()


def test_output_cap_for_negative_window_bundle_skips_clamp():
    # A non-positive window never clamps: the bundle cap keeps its
    # bundled value instead of going negative on the floor-div.
    info = ModelInfo(
        id="m", provider="openai",
        context_window=-100, default_max_tokens=512,
    )
    cap = output_cap_for("openai", info)
    assert cap.tokens == 512
    assert cap.source == "bundle"


def test_iter_sse_lines_whitespace_data_frame_yields_nothing():
    from llmkit.stream_pump import iter_sse_lines

    content = b"data:   \n\n"
    resp = httpx.Response(
        200,
        content=content,
        headers={"content-type": "text/event-stream"},
    )
    resp._stream = httpx._content.ByteStream(content)
    assert list(iter_sse_lines(resp, provider_key="test")) == []
