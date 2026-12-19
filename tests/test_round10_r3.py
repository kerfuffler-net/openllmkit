"""R3 -- the streaming matrix.

Law A: include_reasoning=None preserves everywhere, explicit False
  strips, True includes -- consistent behavior across providers is
  the llmkit value.
- Malformed tool arguments refuse loud on BOTH transports (the sync
  {"_raw": ...} synthetic dies; the strict flush raises instead of
  coercing a non-object to {}).
- M39: ToolCall gains truncated: bool = False, set when the call was
  flushed under a length finish (the parse tree may be incomplete).
- H11: the stream template never yields from inside finally -- the
  final chunk is buffered there and yielded after; a bare
  final_chunk_fn can no longer turn a consumer break into
  RuntimeError('generator ignored GeneratorExit').
- M44: the 2000-char error-message cap applies on the SSE error path.
- M49: streaming validates BEFORE payload build, matching
  non-streaming error precedence.
- M41: the contract docs state the generator reality.

The tolerant fallback, gate-order, and normal-completion guards are green by
design and pin what must NOT change.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import asyncio
import json

import pytest

from llmkit import Message, Role, StreamChunk
from llmkit.errors import LLMKitRequestError, LLMKitProviderError, LLMKitRateLimitError


# --- shared doubles ---------------------------------------------------------

class _StubParseDict:
    def parse(self, raw):
        return {"stub": True}

class _StubPartialJsonDict:
    JSONParser = staticmethod(lambda: _StubParseDict())

class _StubParseList:
    def parse(self, raw):
        return [1, 2]

class _StubPartialJsonList:
    JSONParser = staticmethod(lambda: _StubParseList())

class _FakeResp:
    status_code = 200
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False

class _FakeAsyncResp:
    status_code = 200
    async def __aenter__(self):
        return self
    async def __aexit__(self, *a):
        return False

async def _aiter(items):
    for i in items:
        yield i


# --- H11: the template never yields from finally ---------------------------

def test_h11_sync_bare_final_chunk_fn_survives_break():
    """The footgun pin: a final_chunk_fn with NO lifecycle awareness
    (returns a chunk unconditionally) must not convert a consumer
    break into RuntimeError. Today the template yields from inside
    the finally while GeneratorExit is in flight -- this is red."""
    from llmkit.stream_lifecycle import StreamLifecycle
    from llmkit.stream_template import stream_template, StreamHooks

    gen = stream_template(
        provider_key="mock",
 method="complete_stream",
        messages=[Message(Role.USER, "hi")],
        hooks=StreamHooks(
            open_stream=lambda: _FakeResp(),
            http_error=lambda resp: LLMKitProviderError("mock", 500, "x"),
            events=lambda resp: iter(["e1", "e2"]),
            step_fn=lambda evt: [StreamChunk(text="x")],
            stop_after=lambda: False,
            lifecycle=StreamLifecycle("mock"),
            final_chunk_fn=lambda: StreamChunk(text="FINAL", final=True),
        ),
    )
    assert next(gen).text == "x"
    gen.close()  # today: RuntimeError('generator ignored GeneratorExit')


def test_h11_async_bare_final_chunk_fn_survives_break():
    from llmkit.stream_lifecycle import StreamLifecycle
    from llmkit.stream_template import astream_template, StreamHooks

    async def _drive():
        gen = astream_template(
            provider_key="mock",
 method="acomplete_stream",
            messages=[Message(Role.USER, "hi")],
            hooks=StreamHooks(
                open_stream=lambda: _FakeAsyncResp(),
                http_error=lambda resp: LLMKitProviderError("mock", 500, "x"),
                events=lambda resp: _aiter(["e1", "e2"]),
                step_fn=lambda evt: [StreamChunk(text="x")],
                stop_after=lambda: False,
                lifecycle=StreamLifecycle("mock"),
                final_chunk_fn=lambda: StreamChunk(text="FINAL", final=True),
            ),
        )
        chunk = await gen.__anext__()
        assert chunk.text == "x"
        await gen.aclose()  # today: RuntimeError

    asyncio.run(_drive())


def test_h11_normal_completion_still_yields_final_chunk():
    """Guard: the restructure must not lose the final chunk on a
    normal, fully-consumed stream."""
    from llmkit.stream_lifecycle import StreamLifecycle
    from llmkit.stream_template import stream_template, StreamHooks

    gen = stream_template(
        provider_key="mock",
 method="complete_stream",
        messages=[Message(Role.USER, "hi")],
        hooks=StreamHooks(
            open_stream=lambda: _FakeResp(),
            http_error=lambda resp: LLMKitProviderError("mock", 500, "x"),
            events=lambda resp: iter(["e1", "e2"]),
            step_fn=lambda evt: [StreamChunk(text="x")],
            stop_after=lambda: False,
            lifecycle=StreamLifecycle("mock"),
            final_chunk_fn=lambda: StreamChunk(text="FINAL", final=True),
        ),
    )
    assert [c.text for c in gen] == ["x", "x", "FINAL"]


# --- M37 / H17: law A (None preserves, False strips) -----------------------

def _anth_stream_chunks(include):
    from llmkit.providers.anthropic.sse import (
        _new_anthropic_stream_state,
        _process_anthropic_stream_event,
    )

    state = _new_anthropic_stream_state("anthropic")
    events = [
        ("content_block_start", {"index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": "hm "}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": "ok"}}),
        ("content_block_stop", {"index": 0}),
        ("content_block_start", {"index": 1, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 1, "delta": {"type": "text_delta", "text": "391"}}),
    ]
    out = []
    for et, d in events:
        out += list(_process_anthropic_stream_event(
            et, d, state=state, partialjson_module=None,
            provider_key="anthropic", include_reasoning=include,
        ))
    return out


def test_anthropic_stream_none_preserves_reasoning():
    """Law A: None means 'I didn't say' -- the thinking deltas ride
    chunk.reasoning. Today the coercion bool(None)=False strips them."""
    out = _anth_stream_chunks(None)
    assert "".join(c.reasoning or "" for c in out) == "hm ok"


def test_anthropic_stream_false_strips_reasoning():
    """Guard: explicit False still strips (law A's other half)."""
    out = _anth_stream_chunks(False)
    assert all(c.reasoning is None for c in out)


def test_ollama_stream_none_preserves_thinking():
    from llmkit.stream_lifecycle import StreamLifecycle
    from llmkit.providers.ollama.provider import _step_ollama_stream_line

    line = json.dumps({"message": {"content": "", "thinking": "step 1"}, "done": False})
    chunks = list(_step_ollama_stream_line(
        line, "ollama", StreamLifecycle("ollama"), [], include_reasoning=None,
    ))
    assert len(chunks) == 1
    assert chunks[0].reasoning == "step 1"


def test_no_bool_coercion_remains_in_stream_wiring():
    """Source pin: the provider-level bool(None)->False coercion is
    gone from every streaming wiring (law A rides the tri-state)."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent / "src" / "llmkit"
    for rel in (
        "providers/anthropic/provider.py",
        "providers/ollama/provider.py",
        "providers/gemini/provider.py",
    ):
        t = (root / rel).read_text(encoding="utf-8")
        assert "bool(include_reasoning)" not in t, rel


# --- M44: the SSE error cap --------------------------------------------------

def test_sse_error_message_is_capped():
    from llmkit.providers.anthropic.sse import _handle_error

    data = {"error": {"type": "rate_limit_error", "message": "x" * 5000}}
    with pytest.raises(LLMKitRateLimitError) as exc:
        _handle_error(data, "anthropic")
    msg = str(exc.value)
    assert "[truncated" in msg
    assert len(msg) <= 2150
# --- M50 / M46: sync malformed / non-object tool args refuse loud -----------

def _oai_tool_data(args_str):
    return {
        "choices": [{"message": {
            "content": "",
            "tool_calls": [{"id": "call_1", "type": "function",
                            "function": {"name": "f", "arguments": args_str}}],
        }, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
    }

def test_sync_malformed_json_args_raise():
    """Ruling: the {"_raw": ...} synthetic dict dies; sync raises the
    LLMKitProviderError the streaming twin already raises (one law, both
    transports)."""
    from llmkit.providers.openai.convert import _openai_response_to_chat

    with pytest.raises(LLMKitProviderError, match="Failed to parse"):
        _openai_response_to_chat("openai", "gpt-4o", _oai_tool_data("not json ["))

def test_sync_non_object_args_raise():
    """M46: syntactically valid JSON of the wrong shape violates the
    dict[str, Any] arguments contract -- refuse, never ship it."""
    from llmkit.providers.openai.convert import _openai_response_to_chat

    with pytest.raises(LLMKitProviderError, match="object"):
        _openai_response_to_chat("openai", "gpt-4o", _oai_tool_data("[1, 2]"))
    with pytest.raises(LLMKitProviderError, match="object"):
        _openai_response_to_chat("openai", "gpt-4o", _oai_tool_data("null"))

def test_vllm_sync_malformed_args_raise_too():
    """The vllm parser delegates to the openai one -- the same law
    holds on both server families."""
    from llmkit.providers.vllm.convert import _vllm_response_to_chat

    with pytest.raises(LLMKitProviderError):
        _vllm_response_to_chat("vllm", "m", _oai_tool_data("not json ["))

def test_sync_empty_args_string_is_still_legal():
    """Guard: an empty arguments string is the legitimate empty call."""
    from llmkit.providers.openai.convert import _openai_response_to_chat

    resp = _openai_response_to_chat("openai", "gpt-4o", _oai_tool_data(""))
    assert resp.tool_calls[0].arguments == {}

# --- M47: the strict flush refuses non-object buffers ------------------------

def test_strict_flush_non_object_raises():
    """M47: the strict ([DONE]) flush promised LLMKitProviderError for
    malformed tool arguments; it silently coerced a non-object tree
    to {}. Ruling: raise."""
    from llmkit.providers.openai.sse import _flush_in_flight_strict

    in_flight = {0: {"id": "call_1", "name": "f", "arguments_buffer": "[1, 2]"}}
    with pytest.raises(LLMKitProviderError, match="object"):
        _flush_in_flight_strict(in_flight, _StubPartialJsonList(), "openai")

def test_tolerant_flush_non_object_still_degrades():
    """Guard: the tolerant flush (the truncated-chunk finally) keeps
    its documented degrade -- empty args, never a crash."""
    from llmkit.providers.openai.sse import _flush_in_flight

    in_flight = {0: {"id": "call_1", "name": "f", "arguments_buffer": "[1, 2]"}}
    tcs = _flush_in_flight(in_flight, _StubPartialJsonList())
    assert tcs[0].arguments == {}

# --- M39: the truncated marker rides ToolCall --------------------------------

def _anth_tool_events(stop_reason):
    return [
        ("message_start", {"message": {"usage": {"input_tokens": 1}}}),
        ("content_block_start", {"index": 0, "content_block": {
            "type": "tool_use", "id": "tu_1", "name": "f"}}),
        ("content_block_delta", {"index": 0, "delta": {
            "type": "input_json_delta", "partial_json": '{"a": '}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": stop_reason},
                           "usage": {"output_tokens": 2}}),
        ("message_stop", {}),
    ]

def _anth_run(events):
    from llmkit.providers.anthropic.sse import (
        _new_anthropic_stream_state, _process_anthropic_stream_event,
    )
    state = _new_anthropic_stream_state("anthropic")
    final = None
    for et, d in events:
        for c in _process_anthropic_stream_event(
            et, d, state=state, partialjson_module=_StubPartialJsonDict(),
            provider_key="anthropic", include_reasoning=None,
        ):
            if c.final:
                final = c
    return final

def test_anthropic_length_finish_marks_tool_calls():
    final = _anth_run(_anth_tool_events("max_tokens"))
    assert final is not None and final.finish_reason == "length"
    assert len(final.tool_calls) == 1
    assert final.tool_calls[0].arguments == {"stub": True}
    assert final.tool_calls[0].truncated is True  # red: field absent

def test_anthropic_clean_finish_leaves_calls_unmarked():
    final = _anth_run(_anth_tool_events("end_turn"))
    assert final is not None and final.finish_reason == "stop"
    assert final.tool_calls[0].truncated is False

def _oai_done_chunks(finish, pjson=None):
    from llmkit.providers.openai.sse import (
        _new_openai_stream_state, _openai_stream_terminal,
        _process_openai_stream_line,
    )
    pjson = pjson or _StubPartialJsonDict()
    state = _new_openai_stream_state("openai")
    payload = {"choices": [{"delta": {"tool_calls": [{
        "index": 0, "id": "call_1", "type": "function",
        "function": {"name": "f", "arguments": '{"a": 1'}}]},
        "finish_reason": finish}]}
    out = list(_process_openai_stream_line(
        payload, state=state, partialjson_module=pjson, provider_key="openai"))
    out += list(_openai_stream_terminal(
        state=state, partialjson_module=pjson, provider_key="openai"))
    return out

def test_openai_done_length_finish_marks_flushed_calls():
    final = _oai_done_chunks("length")[-1]
    assert final.final and final.finish_reason == "length"
    assert final.tool_calls[0].truncated is True

def test_openai_done_clean_tool_finish_leaves_calls_unmarked():
    final = _oai_done_chunks("tool_calls")[-1]
    assert final.tool_calls[0].truncated is False

def test_vllm_done_length_finish_marks_flushed_calls():
    from llmkit.providers.openai.sse import _new_openai_stream_state
    from llmkit.providers.openai.sse import _openai_stream_terminal
    from llmkit.providers.openai.sse import _process_openai_stream_line as _process_vllm_stream_line
    from llmkit.providers.openai.profile import VLLM_PROFILE
    state = _new_openai_stream_state("vllm")
    payload = {"choices": [{"delta": {"tool_calls": [{
        "index": 0, "id": "call_1", "type": "function",
        "function": {"name": "f", "arguments": '{"a": 1'}}]},
        "finish_reason": "length"}]}
    out = list(_process_vllm_stream_line(
        payload, state=state, partialjson_module=_StubPartialJsonDict(),
        provider_key="vllm", profile=VLLM_PROFILE, include_reasoning=None, reasoning_declared=False))
    out += list(_openai_stream_terminal(
        state=state, partialjson_module=_StubPartialJsonDict(),
        provider_key="vllm"))
    assert out[-1].tool_calls[0].truncated is True

def test_openai_truncated_final_marks_flushed_calls():
    from llmkit.providers.openai.sse import (
        _new_openai_stream_state, _openai_stream_final,
    )
    state = _new_openai_stream_state("openai")
    state["in_flight"][0] = {"id": "call_1", "name": "f",
                             "arguments_buffer": '{"a": '}
    chunk = _openai_stream_final(state, _StubPartialJsonDict())
    assert chunk is not None and chunk.truncated is True
    assert chunk.tool_calls[0].truncated is True

# --- M49: streaming validates BEFORE the payload build -----------------------

_BAD_ROLE_MSGS = [Message(role=[], content="hi")]

def test_openai_stream_bad_role_is_typed_request_error():
    from llmkit.providers.openai import OpenAIProvider

    p = OpenAIProvider(api_key="test-key")
    with pytest.raises(LLMKitRequestError):
        list(p.complete_stream(CompletionRequest("gpt-4o", _BAD_ROLE_MSGS)))

def test_anthropic_stream_bad_role_is_typed_request_error():
    from llmkit.providers.anthropic import AnthropicProvider

    p = AnthropicProvider(api_key="test-key")
    with pytest.raises(LLMKitRequestError):
        list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", _BAD_ROLE_MSGS)))

def test_gemini_stream_bad_role_is_typed_request_error():
    from llmkit.providers.gemini import GeminiProvider

    p = GeminiProvider(api_key="test-key")
    with pytest.raises(LLMKitRequestError):
        list(p.complete_stream(CompletionRequest("gemini-3.6-flash", _BAD_ROLE_MSGS)))

def test_ollama_stream_bad_role_is_typed_request_error():
    from llmkit.providers.ollama import OllamaProvider

    p = OllamaProvider(base_url="http://x:11434")
    with pytest.raises(LLMKitRequestError):
        list(p.complete_stream(CompletionRequest("llama3.2", _BAD_ROLE_MSGS)))

def test_vllm_stream_bad_role_is_typed_request_error():
    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)
    with pytest.raises(LLMKitRequestError):
        list(p.complete_stream(CompletionRequest("Qwen/Qwen4-35B-A3B-FP8", _BAD_ROLE_MSGS)))

def test_stream_empty_message_error_still_names_method():
    """Guard: the prepare-first validation keeps the h5 method-named
    empty-message error (same text, same class -- fired earlier)."""
    from llmkit.providers.openai import OpenAIProvider

    p = OpenAIProvider(api_key="test-key")
    with pytest.raises(
        LLMKitRequestError, match=r"complete_stream\(\) requires at least one message"
    ):
        list(p.complete_stream(CompletionRequest("gpt-4o", [])))

# --- M41: the contract states the generator reality --------------------------

def test_complete_stream_doc_states_generator_reality():
    import inspect

    from llmkit.provider import LLMProvider

    doc = inspect.getsource(LLMProvider.complete_stream)
    assert "call itself" not in doc
    assert "first" in doc and "next()" in doc

def test_streamchunk_reasoning_comment_settles_law_a():
    import inspect

    from llmkit.types import StreamChunk

    src = inspect.getsource(StreamChunk)
    assert "is not False" in src


def test_sse_accumulator_rejects_non_string_arguments():
    """A tool-call delta fragment that is not a string cannot
    concatenate -- typed malformed-envelope refuse, the accumulation
    side of the strict-flush parse law."""
    from llmkit.errors import LLMKitMalformedResponseError
    from llmkit.providers.openai.sse import _accumulate_tool_call_delta

    in_flight = {0: {"id": "", "name": "f", "arguments_buffer": ""}}
    with pytest.raises(
        LLMKitMalformedResponseError, match="non-string arguments"
    ):
        _accumulate_tool_call_delta(
            in_flight,
            {"index": 0, "function": {"name": "f", "arguments": 7}},
        )


def test_sse_accumulator_rejects_non_dict_function():
    """A truthy non-dict tool-call delta function cannot be read --
    typed malformed-envelope refuse one law with the arguments face."""
    from llmkit.errors import LLMKitMalformedResponseError
    from llmkit.providers.openai.sse import _accumulate_tool_call_delta

    for bad_func in ("oops", 3):
        with pytest.raises(
            LLMKitMalformedResponseError, match="non-object function"
        ):
            _accumulate_tool_call_delta(
                {}, {"index": 0, "function": bad_func})
    # A non-dict function must refuse BEFORE touching in_flight: the
    # buffer stays empty when the guard fires.
    buf = {0: {"id": "", "name": "f", "arguments_buffer": "ok"}}
    with pytest.raises(LLMKitMalformedResponseError):
        _accumulate_tool_call_delta(buf, {"index": 0, "function": 3})
    assert buf[0]["arguments_buffer"] == "ok"
