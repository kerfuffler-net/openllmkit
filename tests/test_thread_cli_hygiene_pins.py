"""The CLI-hygiene cure pins.

The wraps, normalizations, stamps, locks, and scope faces pin the cures'
contracts beside their existing suites. The bench factory face rides the
factory-less fallback's existing onnx pins.
"""
from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace

import pytest

import llmkit.provider as provider_mod
from llmkit.errors import LLMKitProviderError, LLMKitRequestError
from llmkit.messages import Message, Role, TextBlock
from llmkit.model_info import ModelInfo
from llmkit.output_cap import output_cap_for
from llmkit.providers.gemini.convert import (
    _block_to_part,
    _build_chat_payload as gemini_payload,
)
from llmkit.providers.mock.provider import MockLLMProvider
from llmkit.providers.ollama.convert import _messages_to_ollama
from llmkit.providers.ollama.payload import (
    _build_chat_payload as ollama_payload,
)
from llmkit.providers.stub import StubProvider
from llmkit.request import CompletionRequest
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.stream_template import (
    StreamHooks,
    astream_template,
    stream_template,
)

MSGS = [Message(Role.USER, "hi")]


# -- the stream template's typed-wrap arms ---------------------------------


class _FakeStreamResp:
    """Dual-protocol stand-in: the sync templates enter via __enter__,
    the async twin via __aenter__ -- one object serves both pins."""

    status_code = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _stream_hooks(
    boom: Exception | None = None, *, async_mode: bool = False
) -> StreamHooks:
    # The async template enters via an async context manager and
    # drives an async event iterator (apump's AsyncIterable face);
    # the sync twin rides the sync pair. step_fn is the same sync
    # callable in both (the pump's shared-verbatim design).
    if async_mode:

        @asynccontextmanager
        async def open_stream():
            yield _FakeStreamResp()

        async def events(_resp):
            yield "evt"

    else:

        @contextmanager
        def open_stream():
            yield _FakeStreamResp()

        def events(_resp):
            yield "evt"

    def http_error(resp):
        raise AssertionError("no 4xx rides this pin")

    def step_fn(_event):
        if boom is not None:
            raise boom
        return ()

    return StreamHooks(
        open_stream=open_stream,
        http_error=http_error,
        events=events,
        step_fn=step_fn,
        stop_after=lambda: False,
        lifecycle=StreamLifecycle("p"),
        final_chunk_fn=lambda: None,
    )


def test_stream_template_lets_programming_shaped_hook_bugs_pass_through():
    # The classification table: the programming-shaped family keeps
    # its own face -- never wrapped into the retryable status-None
    # form, never retried.
    boom = ValueError("boom")
    with pytest.raises(ValueError) as ei:
        list(
            stream_template(
                provider_key="p", method="complete_stream",
                messages=MSGS, hooks=_stream_hooks(boom),
            )
        )
    assert ei.value is boom


def test_stream_template_lets_the_rest_of_the_family_pass_through():
    # The family's other members keep their own face too (ValueError
    # is pinned above): AttributeError and KeyError ride bare.
    for exc in (AttributeError("boom"), KeyError("boom")):
        with pytest.raises(type(exc)) as ei:
            list(
                stream_template(
                    provider_key="p", method="complete_stream",
                    messages=MSGS, hooks=_stream_hooks(exc),
                )
            )
        assert ei.value is exc


def test_stream_template_wraps_unnamed_hook_failures_typed():
    # Outside the family the wrap face stands: a non-transport
    # failure lands typed in the LLMKitError hierarchy.
    with pytest.raises(
        LLMKitProviderError, match="stream pump failed: boom"
    ) as ei:
        list(
            stream_template(
                provider_key="p", method="complete_stream",
                messages=MSGS, hooks=_stream_hooks(RuntimeError("boom")),
            )
        )
    assert ei.value.provider == "p"
    # The declared face: the deterministic-bug wrap never reads
    # retryable (the classifier reads the subclass's declaration) --
    # a deterministic bug never burns the retry budget.
    assert ei.value.retryable is False


def test_unnamed_hook_face_is_classifier_non_retryable():
    from llmkit.retry import _is_retryable
    from llmkit.stream_template import _UnnamedHookFaceError

    assert _is_retryable(
        _UnnamedHookFaceError("p", None, "stream pump failed: boom")
    ) is False


def test_stream_template_typed_errors_pass_through():
    typed = LLMKitRequestError("fix the input")
    with pytest.raises(LLMKitRequestError) as ei:
        list(
            stream_template(
                provider_key="p", method="complete_stream",
                messages=MSGS, hooks=_stream_hooks(typed),
            )
        )
    assert ei.value is typed


def test_astream_template_lets_programming_shaped_hook_bugs_pass_through():
    boom = ValueError("boom")

    async def run():
        async for _chunk in astream_template(
            provider_key="p", method="acomplete_stream",
            messages=MSGS,
            hooks=_stream_hooks(boom, async_mode=True),
        ):
            pass

    with pytest.raises(ValueError) as ei:
        asyncio.run(run())
    assert ei.value is boom


def test_astream_template_lets_the_rest_of_the_family_pass_through():
    # The async twin of the sync family pin: AttributeError and
    # KeyError ride bare (the twins are intentionally parallel).
    for exc in (AttributeError("boom"), KeyError("boom")):

        async def run(_exc=exc):
            async for _chunk in astream_template(
                provider_key="p", method="acomplete_stream",
                messages=MSGS,
                hooks=_stream_hooks(_exc, async_mode=True),
            ):
                pass

        with pytest.raises(type(exc)) as ei:
            asyncio.run(run())
        assert ei.value is exc


def test_astream_template_wraps_unnamed_hook_failures_typed():
    async def run():
        async for _chunk in astream_template(
            provider_key="p", method="acomplete_stream",
            messages=MSGS,
            hooks=_stream_hooks(RuntimeError("boom"), async_mode=True),
        ):
            pass

    with pytest.raises(LLMKitProviderError, match="stream pump failed: boom"):
        asyncio.run(run())


def test_stream_template_decode_face_keeps_the_retryable_wrap():
    # The end-to-end C1 pin: a decode failure from the provider's
    # step function comes out as the retryable status-None face --
    # the documented transient-decode retry stays live. Deleting or
    # re-ordering the template's decode arm fails this pin.
    import json as _json

    with pytest.raises(LLMKitProviderError,
                       match="stream decode failed") as ei:
        list(
            stream_template(
                provider_key="p", method="complete_stream",
                messages=MSGS,
                hooks=_stream_hooks(_json.JSONDecodeError("x", "y", 0)),
            )
        )
    assert ei.value.status is None


# -- the ollama tool_choice faces ------------------------------------------


def test_ollama_tool_choice_string_lowercases_canonical_modes():
    for raw, want in (("AUTO", "auto"), ("None", "none"),
                      ("REQUIRED", "required"), ("Auto", "auto")):
        payload = ollama_payload(
            "mock/a", MSGS, stream=False, tool_choice=raw
        )
        assert payload["tool_choice"] == want
    # An unrecognized spelling rides verbatim (the escape hatch).
    payload = ollama_payload("mock/a", MSGS, stream=False, tool_choice="Tool")
    assert payload["tool_choice"] == "Tool"


def test_ollama_tool_choice_dict_rides_a_copy():
    tc = {"type": "tool", "name": "x"}
    payload = ollama_payload("mock/a", MSGS, stream=False, tool_choice=tc)
    assert payload["tool_choice"] == tc
    assert payload["tool_choice"] is not tc


# -- the converter block-loop faces ----------------------------------------


def test_ollama_messages_refuse_unknown_block_types():
    msg = Message(Role.USER, [TextBlock("hi"), {"bogus": True}])
    with pytest.raises(LLMKitRequestError, match="unexpected content block"):
        _messages_to_ollama([msg])


def test_gemini_block_converter_refuses_unknown_blocks_typed():
    with pytest.raises(LLMKitRequestError, match="Unsupported content block"):
        _block_to_part({"bogus": True})


# -- the output-cap resolved-row faces -------------------------------------


def test_ollama_cap_reads_the_resolved_row_when_present():
    info = ModelInfo(id="m", provider="ollama",
                     context_window=1024, max_output_tokens=64)
    payload = ollama_payload("mock/m", MSGS, stream=False, model_info=info)
    cap = output_cap_for("ollama", info).tokens
    assert payload["options"]["num_predict"] == cap
    assert cap <= info.max_output_tokens


def test_gemini_cap_reads_the_resolved_row_when_present():
    info = ModelInfo(id="m", provider="gemini",
                     context_window=1024, max_output_tokens=64)
    payload = gemini_payload("gemini/m", MSGS, model_info=info)
    cap = output_cap_for("gemini", info).tokens
    assert payload["generationConfig"]["maxOutputTokens"] == cap
    assert cap <= info.max_output_tokens


# -- the mock's recording-thread face ---------------------------------------


def test_mock_records_calls_under_threads():
    mock = MockLLMProvider()
    req = CompletionRequest("helmsman", [Message(Role.USER, "hi")])
    threads = [
        threading.Thread(target=mock.complete, args=(req,))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    complete_calls = [r for r in mock.calls if r.method == "complete"]
    assert len(complete_calls) == 4


# -- the stub's instance-shadow face ----------------------------------------


def test_direct_stub_construction_writes_instance_shadow_only():
    a = StubProvider(key="alpha", reason="alpha reason")
    b = StubProvider(key="beta", reason="beta reason")
    assert a._reason == "alpha reason"
    assert b._reason == "beta reason"
    # No constructor touched the class slot (the registry law).
    assert StubProvider._reason == ""


# -- the bench's per-worker client factory ----------------------------------


def _bench_args(**kw):
    base = {
        "models": ["mock/a", "mock/b"],
        "prompt": "hello there",
        "prompt_file": None,
        "prompt_dir": None,
        "runs": 4,
        "stream": False,
        "parallel": 1,
        "json": True,
        "no_warmup": True,
        "seed": None,
    }
    base.update(kw)
    from llmkit.cli_options import BenchOptions
    return BenchOptions(**base)


def test_bench_workers_build_one_client_each(capsys):
    made: list[int] = []
    closed: list[int] = []
    lock = threading.Lock()

    def factory():
        with lock:
            made.append(1)
        return SimpleNamespace(
            resolve_model_info=lambda *a, **k: None,
            close=lambda: closed.append(1),
        )

    client = SimpleNamespace(resolve_model_info=lambda *a, **k: None)
    from llmkit.cli_bench import run_bench
    run_bench(
        _bench_args(models=["mock/a"], runs=4, parallel=3),
        client, client_factory=factory,
    )
    out = json.loads(capsys.readouterr().out)
    # One prompt x 4 runs x 1 model = 4 measured cells.
    assert len(out["records"]) == 4
    # Per-worker reuse: 4 cells over up to 3 workers rides strictly
    # fewer builds than cells -- a per-cell regression would build 4
    # and fail this bound.
    assert 1 <= len(made) <= 3
    # The built products close exactly once each with the pool.
    assert len(closed) == len(made)


# -- the error-cap one-home face --------------------------------------------


def test_helper_returned_artifact_stays_capped():
    import httpx

    from llmkit import errors

    p = MockLLMProvider()
    long = "x" * (errors.MAX_ERROR_MESSAGE_CHARS + 400)
    resp = httpx.Response(500, json={"error": {"code": "boom", "message": long}})
    code, msg = p._code_and_message_from_body(p._response_body(resp), 500)
    assert code == "boom"
    assert len(msg) <= errors.MAX_ERROR_MESSAGE_CHARS + 40
    assert "truncated" in msg
    # Direct construction stays capped too (two faces, one law).
    exc = LLMKitProviderError("p", 500, long)
    assert len(exc.message) == errors.MAX_ERROR_MESSAGE_CHARS


# -- the hint constants' provider-agnostic face ------------------------------


def test_capability_hints_are_provider_agnostic():
    assert "(onnx)" not in provider_mod._EMBED_IMAGES_HINT
    assert "(onnx)" not in provider_mod._TRANSCRIBE_HINT
    assert "(onnx)" not in provider_mod._SPEAK_HINT


def test_vllm_live_rows_stamp_source_and_fetched_at_unconditionally(monkeypatch):
    from llmkit.model_info_parse import SOURCE_LIVE
    from llmkit.providers.vllm.provider import VllmProvider

    class _Resp:
        status_code = 200
        content = json.dumps(
            {"data": [{"id": "m/with-len", "max_model_len": 4096},
                      {"id": "m/no-len"}]}
        ).encode()

    class _Transport:
        def get(self, url, headers=None):
            return _Resp()

        def parse_json(self, resp):
            return json.loads(resp.content)

    p = VllmProvider(api_key="k", base_url="http://127.0.0.1:9/")
    monkeypatch.setattr(p, "_transport", _Transport())
    infos = p.list_models_full()
    assert len(infos) == 2
    for info in infos:
        assert info.source == SOURCE_LIVE
        assert info.fetched_at is not None


def test_stream_template_programmer_error_keeps_own_face():
    # A deterministic hook bug keeps its own TypeError: the wrapped
    # status-None form reads retryable to the classifier, so the raw
    # raise is the non-retryable face (the permanent members list).
    with pytest.raises(TypeError, match="hook bug"):
        list(
            stream_template(
                provider_key="p", method="complete_stream",
                messages=MSGS,
                hooks=_stream_hooks(TypeError("hook bug")),
            )
        )


def test_astream_template_programmer_error_keeps_own_face():
    # The async arm mirrors the sync face (both templates carry the
    # same pass-through arm).
    async def run():
        async for _chunk in astream_template(
            provider_key="p", method="acomplete_stream",
            messages=MSGS,
            hooks=_stream_hooks(TypeError("hook bug"), async_mode=True),
        ):
            pass

    with pytest.raises(TypeError, match="hook bug"):
        asyncio.run(run())
