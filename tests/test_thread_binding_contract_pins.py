"""Pins for the typed-boundary, thread-safety, and binding contracts
beside their existing suites."""

from __future__ import annotations

import asyncio
import json
import threading

import pytest

from llmkit import Tool, ToolResultBlock
from llmkit.density import estimate_request
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitJsonError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.json_parse import parse_json
from llmkit.messages import Message, Role, ToolUseBlock, validate_messages
from llmkit.providers.mock.provider import MockLLMProvider
from llmkit.request import CompletionRequest
from llmkit.types import ChatResponse, StreamChunk, TokenUsage


def _req(model: str = "helmsman") -> CompletionRequest:
    return CompletionRequest(model, [Message(Role.USER, "hi")])


async def _drain(gen) -> list:
    out = []
    async for chunk in gen:
        out.append(chunk)
    return out


# -- the json failure rungs name the actual attempted steps -------------------


def test_failure_rungs_name_the_actual_attempted_steps():
    with pytest.raises(LLMKitJsonError) as e:
        parse_json("no json here at all")
    # The salvage step's name matches what a SUCCESSFUL salvage run
    # records -- consumer diagnostics that match on rung names stay
    # true on the failure face.
    assert tuple(e.value.rungs) == ("decode", "salvage_object", "repair")
    assert isinstance(e.value.diagnosis, str) and e.value.diagnosis.strip()


# -- nested non-string keys refuse at every level (both faces) ----------------


def test_tool_nested_non_string_keys_refuse_typed():
    with pytest.raises(LLMKitRequestError, match="every level"):
        Tool(name="t", description="d", parameters={"ok": {1: 2}})
    with pytest.raises(LLMKitRequestError, match="every level"):
        Tool(name="t", description="d", parameters={1: "x"})
    with pytest.raises(LLMKitRequestError, match="every level"):
        Tool(
            name="t", description="d",
            parameters={"ok": {"deep": [{"k": {2: 3}}]}},
        )
    with pytest.raises(LLMKitRequestError, match="every level"):
        Tool(
            name="t", description="d",
            provider_options={"deep": {"bad": {2: 3}}},
        )
    # json.dumps serializes tuples as arrays: a tuple-nested key
    # coerces on the wire like any dict-nested one.
    with pytest.raises(LLMKitRequestError, match="every level"):
        Tool(name="t", description="d", parameters={"ok": ({1: 2},)})


def test_tool_use_block_nested_non_string_keys_refuse_typed():
    block = ToolUseBlock(id="c1", name="n", input={"ok": {"nested": {2: 3}}})
    with pytest.raises(LLMKitRequestError, match="every level"):
        validate_messages([Message(Role.ASSISTANT, [block])])
    block2 = ToolUseBlock(id="c2", name="n", input={"a": ({1: 2},)})
    with pytest.raises(LLMKitRequestError, match="every level"):
        validate_messages([Message(Role.ASSISTANT, [block2])])


# -- the ollama response types its content face -------------------------------


def test_ollama_response_types_non_string_content():
    from llmkit.providers.ollama.convert import _ollama_response_to_chat

    ok = _ollama_response_to_chat(
        "ollama", "m", {"message": {"content": "hi"}})
    assert ok.text == "hi"
    empty = _ollama_response_to_chat(
        "ollama", "m", {"message": {}})
    assert empty.text == ""
    with pytest.raises(LLMKitProviderError, match="not a string"):
        _ollama_response_to_chat("ollama", "m", {"message": {"content": {}}})


# -- the ollama stream delta types its content face ---------------------------


def test_ollama_stream_line_types_non_string_content():
    from llmkit.providers.ollama.payload import _parse_stream_line

    with pytest.raises(LLMKitProviderError, match="not a string"):
        _parse_stream_line(
            "ollama",
            json.dumps({"message": {"content": {"bad": 1}}, "done": False}),
        )
    with pytest.raises(LLMKitProviderError, match="not a string"):
        _parse_stream_line(
            "ollama",
            json.dumps({"message": {"content": [1, 2]}, "done": False}),
        )
    # A missing content resolves to the empty delta.
    delta, _fr, _u, _d, _done, _tcs = _parse_stream_line(
        "ollama", json.dumps({"message": {}, "done": False}))
    assert delta == ""


# -- the gemini part text faces refuse non-string shapes typed ----------------


def test_gemini_parser_types_non_string_part_text():
    from llmkit.providers.gemini.parse import _handle_gemini_sse_event
    from llmkit.providers.gemini.parse import (
        _parse_response as gem_parse,
    )

    with pytest.raises(LLMKitProviderError, match="part text"):
        gem_parse(
            "gemini", "m",
            {"candidates": [{"content": {"parts": [{"text": 5}]}}]},
        )
    with pytest.raises(LLMKitProviderError, match="part text"):
        _handle_gemini_sse_event(
            {"candidates": [{"content": {"parts": [{"text": {"deep": 1}}]}}]},
            provider_key="gemini",
        )


# -- the streaming script dispatch refuses mistake shapes (both spellings) ----


def test_stream_script_refuses_non_sequence_shapes_sync():
    mock = MockLLMProvider(responses={"complete_stream": {"not": "a list"}})
    with pytest.raises(LLMKitConfigurationError, match="must be a sequence"):
        list(mock.complete_stream(_req()))
    mock2 = MockLLMProvider(responses={"complete_stream": ChatResponse()})
    with pytest.raises(LLMKitConfigurationError, match="ChatResponse"):
        list(mock2.complete_stream(_req()))
    mock3 = MockLLMProvider(responses={"complete_stream": lambda r: []})
    with pytest.raises(LLMKitConfigurationError, match="callable is"):
        list(mock3.complete_stream(_req()))
    # A bare string would stream per-character: the same refusal face.
    mock5 = MockLLMProvider(responses={"complete_stream": "oops"})
    with pytest.raises(LLMKitConfigurationError, match="got str"):
        list(mock5.complete_stream(_req()))
    # A legitimate script still streams: a list of rows.
    mock4 = MockLLMProvider(responses={"complete_stream": [StreamChunk(text="x")]})
    assert [c.text for c in mock4.complete_stream(_req())] == ["x"]


def test_stream_script_refuses_non_sequence_shapes_async():
    mock = MockLLMProvider(responses={"complete_stream": {"bad": 1}})
    with pytest.raises(LLMKitConfigurationError, match="must be a sequence"):
        asyncio.run(_drain(mock.acomplete_stream(_req())))
    mock2 = MockLLMProvider(responses={"complete_stream": lambda r: []})
    with pytest.raises(LLMKitConfigurationError, match="callable is"):
        asyncio.run(_drain(mock2.acomplete_stream(_req())))


# -- an exception script surfaces to every concurrent consumer ----------------


def test_exception_script_surfaces_through_concurrent_consumption():
    err = RuntimeError("scripted")
    mock = MockLLMProvider(responses={"complete_stream": err})
    results: list[str] = []
    barrier = threading.Barrier(2)

    def consume():
        barrier.wait()
        try:
            list(mock.complete_stream(_req()))
            results.append("no-raise")
        except RuntimeError as e:
            results.append("raised" if e is err else "wrong-error")

    threads = [threading.Thread(target=consume) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == ["raised", "raised"], results


# -- the calibration load is single-flight; the reload swap is atomic ---------


def test_calibration_load_is_single_flight(monkeypatch):
    import time

    import llmkit.density as D

    counts = {"n": 0}
    orig = D._read_and_validate_families

    def counting():
        time.sleep(0.05)
        counts["n"] += 1
        return orig()

    monkeypatch.setattr(D, "_read_and_validate_families", counting)
    monkeypatch.setattr(D, "_FAMILIES", None)
    errors: list[Exception] = []
    barrier = threading.Barrier(4)

    def racer():
        barrier.wait()
        try:
            D._load_families()
        except Exception as e:  # pragma: no cover -- never expected
            errors.append(e)

    threads = [threading.Thread(target=racer) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    # The module lock owned the load: four contending racers read and
    # validate the calibration exactly once.
    assert counts["n"] == 1, counts
    assert D._FAMILIES is not None
    # The reload door still serves a validated dict after the swap.
    D.reload_families()
    assert D._FAMILIES is not None


# -- the exception-check read rides the state lock; the raise stays honest ----


def test_exception_script_raised_error_is_recorded():
    err = RuntimeError("scripted")
    mock = MockLLMProvider(responses={"complete_stream": err})
    with pytest.raises(RuntimeError, match="scripted"):
        list(mock.complete_stream(_req()))
    # The record carries the face even though the stream died.
    assert mock.calls[-1].method == "complete_stream"
    assert mock.calls[-1].raised_error is err


# -- empty env values resolve to None, never the empty string ------------------


def test_provider_axis_spells_none_when_unset(monkeypatch):
    from llmkit.cli_client import resolve_provider
    from llmkit.cli_options import ProviderOptions

    monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
    assert resolve_provider(ProviderOptions()) is None
    monkeypatch.setenv("LLMKIT_PROVIDER", "")
    assert resolve_provider(ProviderOptions()) is None
    monkeypatch.setenv("LLMKIT_PROVIDER", "openai")
    assert resolve_provider(ProviderOptions()) == "openai"


# -- the estimate axis reads the documented default model axis -----------------


def test_estimate_axis_reads_llmkit_model(monkeypatch):
    from llmkit.cli_client import resolve_model
    from llmkit.cli_options import ProviderOptions

    monkeypatch.delenv("LLMKIT_MODEL", raising=False)
    assert resolve_model(ProviderOptions(), capability="estimate") is None
    monkeypatch.setenv("LLMKIT_MODEL", "")
    assert resolve_model(ProviderOptions(), capability="estimate") is None
    monkeypatch.setenv("LLMKIT_MODEL", "openai/gpt-4o")
    assert (
        resolve_model(ProviderOptions(), capability="estimate")
        == "openai/gpt-4o"
    )


# -- the private-copy wrapper carries its law; the base read answers default --


def test_private_copy_wrapper_delegates_to_the_shared_home(monkeypatch):
    import llmkit.provider as P
    import llmkit.provider_models as PM

    calls: list = []
    sentinel = object()
    # The wrapper's body resolves private_info_copy from its home
    # module's globals: patching that binding proves the delegation
    # (one indirection to the shared home), not an inlined copy.
    monkeypatch.setattr(
        PM, "private_info_copy", lambda info: calls.append(info) or sentinel)
    assert P.LLMProvider._private_info_copy("row") is sentinel  # type: ignore[arg-type]
    assert calls == ["row"]


def test_capabilities_of_bare_defaults_and_a_wrong_shape_refuses():
    from llmkit.capabilities import ProviderCapabilities, capabilities_of

    class _WrongCaps:
        capabilities = "ollama"

    assert capabilities_of(object()) == ProviderCapabilities()
    assert capabilities_of(MockLLMProvider).trusts_unknown_models is True
    # A wrong-SHAPE declaration refuses typed at the reader, never a
    # silent degrade with no diagnostic.
    with pytest.raises(LLMKitConfigurationError, match="declares"):
        capabilities_of(_WrongCaps())


# -- the malformed options face at the streaming-refusal home is ---------------
# -- per-call input validation, not a provider capability gap -------------------


def test_streaming_refusal_refuses_a_non_dict_options_face_typed():
    p = MockLLMProvider()
    with pytest.raises(LLMKitRequestError, match="options must be a dict or None"):
        p._refuse_streaming(
            options="tools", tools=None, capability="streaming",
            complete_name="complete()")
    with pytest.raises(LLMKitRequestError, match="options must be a dict or None"):
        p._refuse_streaming(
            options=["tools"], tools=None, capability="streaming",
            complete_name="complete()")


# -- the tool graph demands a preceding open call id --------------------------


def test_tool_graph_demands_a_preceding_open_call_id():
    msgs = [
        Message(Role.ASSISTANT, [ToolUseBlock(id="c1", name="n", input={})]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id="c9", content="x")]),
    ]
    with pytest.raises(LLMKitRequestError, match="no preceding open"):
        validate_messages(msgs)


# -- the mock default stream carries the uniform terminal-final row ------------


def test_mock_default_stream_terminal_chunk_carries_final():
    mock = MockLLMProvider()
    chunks = list(mock.complete_stream(_req()))
    assert chunks[-1].finish_reason == "stop"
    assert chunks[-1].final is True


# -- the no-op accumulated call returns self (the documented identity) ---------


def test_token_usage_accumulated_noop_returns_self():
    t = TokenUsage()
    assert t.accumulated("mock/x", None, None) is t


# -- the whisper shape reads stay typed on a short rank ------------------------


def test_whisper_kv_cache_types_a_short_shape_rank():
    class _In:
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape

    class _Out:
        def __init__(self, name):
            self.name = name

    # The declared past input exists (the naming convention holds)
    # but ranks short: indexing shape[3] is an IndexError face, and
    # the short-rank arm must answer it typed like the value faces.
    session = type("_S", (), {})()
    session.get_inputs = lambda: [
        _In("past_key_values.0.decoder.key", ["batch_size", 2]),
        _In("input_ids", [1]),
        _In("encoder_hidden_states", [1, 8]),
        _In("use_cache_branch", [1]),
    ]
    session.get_outputs = lambda: [
        _Out("logits"),
        _Out("present.0.decoder.key"),
    ]
    from llmkit.providers.onnx.whisper_kv_cache import WhisperKVCache

    with pytest.raises(LLMKitConfigurationError, match="head dim"):
        WhisperKVCache(session)


# -- provider.py stays under the re-merge ceiling -------


def test_provider_module_stays_under_the_ceiling():
    import pathlib

    provider = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "llmkit" / "provider.py"
    )
    n = len(provider.read_text(encoding="utf-8").splitlines())
    assert n < 1150, f"provider.py drifted back to {n} lines"


# -- the capability fail-open boundary: transport opens, caller-input fails ----


def test_capability_fail_open_boundary_reads_typed():
    import llmkit.cli_helpers.capability as cap_mod

    class _C:
        def __init__(self, raiser):
            self._raiser = raiser

        def list_models_full(self, provider=None):
            raise self._raiser

    # A caller-input/config error from the listing call fails LOUD.
    with pytest.raises(LLMKitRequestError, match="broken config"):
        cap_mod.check_model_capability(
            "openai/m1", cap_mod.EMBED_CAPABILITY,
            _C(LLMKitRequestError("broken config")))
    # A transport-family error still fails OPEN on the explicit
    # inherit opt-out (the default is fail-closed).
    ok, _reason = cap_mod.check_model_capability(
        "openai/m1", cap_mod.EMBED_CAPABILITY,
        _C(LLMKitProviderError("openai", 503, "boom")), policy="inherit")
    assert ok is True


# -- the /model commit: an invalidate raise never leaves the model swapped ----


def test_model_swap_invalidate_raise_leaves_model_unchanged(monkeypatch):
    from types import SimpleNamespace

    from llmkit.cli_slash._models import _cmd_model

    monkeypatch.setattr(
        "llmkit.cli_slash.check_model_capability", lambda *a, **k: (True, ""))

    class _C:
        def invalidate_provider(self, key):
            raise RuntimeError("boom")

    st = SimpleNamespace(model="mock/helmsman", client=_C())
    with pytest.raises(RuntimeError, match="boom"):
        _cmd_model(st, "mock/other")
    assert st.model == "mock/helmsman"

    class _C2:
        def invalidate_provider(self, key):
            pass

    st2 = SimpleNamespace(model="mock/helmsman", client=_C2())
    _cmd_model(st2, "mock/other")
    assert st2.model == "mock/other"


# -- the anthropic empty-text strip beside tool_use logs its warning ----------


def test_anthropic_strip_beside_tool_use_logs_a_warning(caplog):
    from llmkit.messages import TextBlock
    from llmkit.providers.anthropic.convert import _messages_to_anthropic

    msgs = [
        Message(Role.ASSISTANT, [
            ToolUseBlock(id="c1", name="n", input={}),
            TextBlock(""),
        ]),
    ]
    with caplog.at_level("WARNING", logger="llmkit.providers.anthropic"):
        _system, turns = _messages_to_anthropic(msgs)
    content = turns[0]["content"]
    assert not any(
        b.get("type") == "text" and b.get("text") == "" for b in content)
    assert "stripped" in caplog.text, caplog.text


# -- the mock seen-models strip derives bare ids from prefixed calls ----------


def test_mock_seen_models_strip_prefixed_calls():
    mock = MockLLMProvider()
    mock.complete(CompletionRequest("ollama/llava", [Message(Role.USER, "hi")]))
    assert "llava" in mock.list_models()


# -- the embed boundary keeps its empty-input_type refusal at one home ---------


def test_embed_empty_input_type_refuses_typed():
    from llmkit.client import LLMClient

    client = LLMClient(default_provider="mock", default_model="mock/helmsman")
    with pytest.raises(LLMKitRequestError, match="must be None or one of"):
        client.embed(["hi"], input_type="")


# -- the schema depth gate rides the shared walker ----------------------


def test_schema_depth_gate_the_shared_walker_home():
    from llmkit.schema_utils import (
        inject_additional_properties_false,
        validate_anthropic_format_schema,
        _MAX_SCHEMA_DEPTH,
    )
    node = {}
    cur = node
    for _ in range(_MAX_SCHEMA_DEPTH + 30):
        cur["properties"] = {"a": {}}
        cur = cur["properties"]["a"]
    cyc = {}
    cyc["properties"] = {"a": cyc}
    for walker in (inject_additional_properties_false,
                   validate_anthropic_format_schema):
        for schema in (node, cyc):
            with pytest.raises(LLMKitRequestError,
                               match="exceeds the maximum nesting depth"):
                walker(schema)


# -- the string-key walk carries its own depth gate ---------------------


def test_keys_walk_depth_gate_typed():
    from llmkit.messages import validate_messages
    deep = {}
    cur = deep
    for _ in range(150):
        cur["a"] = {}
        cur = cur["a"]
    cyc = {}
    cyc["self"] = cyc
    with pytest.raises(LLMKitRequestError, match="walk depth"):
        validate_messages([
            Message(Role.ASSISTANT,
                    [ToolUseBlock(id="c1", name="n", input=deep)])])
    with pytest.raises(LLMKitRequestError, match="walk depth"):
        validate_messages([
            Message(Role.ASSISTANT,
                    [ToolUseBlock(id="c1", name="n", input={"ok": cyc})])])
    with pytest.raises(LLMKitRequestError, match="walk depth"):
        Tool(name="t", description="d", parameters=deep)


# -- the estimate mirrors the wire's provider-only payloads --------------


def test_estimate_request_counts_provider_payloads():
    base = estimate_request([
        Message(Role.ASSISTANT, [ToolUseBlock(id="c1", name="n", input={"a": 1})]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="r")]),
    ])
    withpd = estimate_request([
        Message(Role.ASSISTANT, [ToolUseBlock(
            id="c1", name="n", input={"a": 1},
            provider_data={"extra": "x" * 400})]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="r")]),
    ])
    assert withpd.tokens > base.tokens
    t_plain = Tool(name="t", description="d", parameters={})
    t_opts = Tool(name="t", description="d", parameters={},
                  provider_options={"k": "y" * 400})
    b = estimate_request([Message(Role.USER, "hi")], tools=[t_plain]).tokens
    p = estimate_request([Message(Role.USER, "hi")], tools=[t_opts]).tokens
    assert p > b


# -- the anthropic sse stream events refuse malformed slots typed --------


def test_anthropic_sse_malformed_slots_typed():
    from llmkit.providers.anthropic import sse
    from llmkit.errors import LLMKitMalformedResponseError

    with pytest.raises(LLMKitMalformedResponseError, match="content_block"):
        sse._handle_content_block_start(
            {"content_block": "bad"}, {}, provider_key="anthropic")
    with pytest.raises(LLMKitMalformedResponseError, match="delta"):
        sse._handle_content_block_delta(
            {"delta": "bad", "index": 0}, {}, provider_key="anthropic")
    with pytest.raises(LLMKitMalformedResponseError, match="usage"):
        sse._extract_usage({"usage": "bad"})
    with pytest.raises(LLMKitMalformedResponseError, match="message"):
        sse._extract_usage_from_message_start({"message": "bad"})
    with pytest.raises(LLMKitMalformedResponseError, match="delta"):
        sse._handle_message_delta({"delta": "bad"}, provider_key="anthropic")
    # The well-formed happy paths still ride: the usage rows are
    # extracted with the canonical keys, a bool index refuses typed
    # instead of silently addressing open block 1.
    ok = sse._handle_message_start(
        {"message": {"usage": {"input_tokens": 25}}}, "anthropic")
    assert ok is not None and ok.usage is not None
    assert ok.usage["input_tokens"] == 25
    with pytest.raises(LLMKitMalformedResponseError, match="index"):
        sse._handle_content_block_delta(
            {"delta": {"type": sse._DELTA_TEXT, "text": "x"},
             "index": True}, {}, provider_key="anthropic")
    still = sse._handle_content_block_delta(
        {"delta": {"type": sse._DELTA_TEXT, "text": "x"}, "index": 0},
        {}, provider_key="anthropic")
    assert still.chunk is None  # no open blocks: no chunk rides


# -- the mock embed parser refuses malformed vectors typed ---------------


def test_mock_embed_malformed_vectors_typed():
    for bad in ("not-a-row", [["x", 1]], [["ok", 7]]):
        with pytest.raises(LLMKitRequestError, match="vectors"):
            MockLLMProvider(responses={"embed": bad}).embed("m", ["hi"])
    # A dict canned value rides wrapped into the body and refuses
    # typed at the list gate (it bare-crashed before the typed face).
    with pytest.raises(LLMKitRequestError, match="must be a list"):
        MockLLMProvider(
            responses={"embed": {"vectors": [[1, 2]]}}
        ).embed("m", ["hi"])
    good = MockLLMProvider(responses={"embed": [[1, 2]]})
    assert good.embed("m", ["hi"]) == [[1.0, 2.0]]


# -- the onnx async embed faces hop to a worker thread --------------------


def test_onnx_async_embed_hops_off_the_loop():
    import threading
    from llmkit.providers.onnx.provider import OnnxProvider

    pr = OnnxProvider.__new__(OnnxProvider)
    seen = {}

    def fake_embed(model, texts, *, input_type=None):
        seen["t"] = threading.get_ident()
        return [[0.1, 0.2]]

    pr.embed = fake_embed
    out = asyncio.run(pr.aembed("m", ["hi"]))
    assert out == [[0.1, 0.2]]
    assert seen["t"] != threading.get_ident()

    pr2 = OnnxProvider.__new__(OnnxProvider)
    seen2 = {}

    def fake_embed_images(model, images):
        seen2["t"] = threading.get_ident()
        return [[0.1, 0.2]]

    pr2.embed_images = fake_embed_images
    out2 = asyncio.run(pr2.aembed_images("m", [b"ab"]))
    assert out2 == [[0.1, 0.2]]
    assert seen2["t"] != threading.get_ident()


# -- the stub probe catches the LLMKitError face -------------------------


def test_stub_probe_catches_llmkit_error_arm():
    import llmkit.capabilities as pm
    from llmkit import model_info as mi
    from llmkit.errors import LLMKitError

    def raiser(key):
        raise LLMKitError("broken caps")

    saved = pm.capabilities_of
    pm.capabilities_of = raiser
    try:
        # The broadened arm warns and reads strict-False, never escapes.
        assert mi._provider_declares_stub("mock") is False
    finally:
        pm.capabilities_of = saved
