"""Typed-boundary + parity cures.

Config retry knobs' finite rung at validate(), record_usage's
finite/negative gates on the shared shape helper, ResponseSchema.strict's
bool refusal, ToolUseBlock.provider_data's serializable gate, the
fetch_hook catch-widen with its cache-less degraded row, the OpenAI SSE
tool-call-delta container guard, the convert tools guard, the capability
typed refusal, the REPL debug guard, the mock dict-shorthand five-key
parity, the mock default-parse face, and the spec doc-truth rider rows.
Every pin rides a premise verified against source before this pin was
written.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from llmkit import (
    AsyncLLMClient,
    ClientConfig,
    LLMKitConfigurationError,
    LLMKitRequestError,
    Message,
    Role,
    Tool,
    ToolCall,
)
from llmkit.errors import LLMKitMalformedResponseError
from llmkit.client import LLMClient
from llmkit.cli_helpers.repl import do_user_turn
from llmkit.cli_state import ReplState
from llmkit.density import estimate_request
from llmkit.messages import ToolUseBlock, validate_messages
from llmkit.providers.mock import MockLLMProvider
from llmkit.request import CompletionRequest
from llmkit.types import ResponseSchema, ToolChoice


# -- ClientConfig: the retry knobs' finite rung --------------------------


def test_retry_knobs_refuse_non_finite_at_validate():
    # NaN compares False to everything, so the negative rung alone
    # would let a non-finite value ride. On retries the whole-number
    # rung fires first (a float retries is not a count, so nan is
    # caught there); the float knobs' finite rung owns their face
    # (construction is inert until validate runs).
    with pytest.raises(LLMKitConfigurationError, match="whole number"):
        ClientConfig(default_retries=float("nan")).validate()
    with pytest.raises(LLMKitConfigurationError, match="must be a finite number"):
        ClientConfig(retry_budget=float("inf")).validate()
    with pytest.raises(LLMKitConfigurationError, match="must be a finite number"):
        ClientConfig(retry_backoff=float("nan")).validate()


def test_retry_knobs_legal_values_ride_validate():
    ClientConfig(default_retries=3, retry_budget=5.0, retry_backoff=0.25).validate()


# -- record_usage: the finite/negative gates -----------------------------


def test_record_usage_refuses_non_finite_and_negative():
    client = LLMClient(default_provider="mock", default_model="mock/helmsman")
    with pytest.raises(LLMKitRequestError, match="integer token count"):
        client.record_usage("mock/helmsman", {"input_tokens": float("nan")})
    with pytest.raises(LLMKitRequestError, match="integer token count"):
        client.record_usage("mock/helmsman", {"output_tokens": float("inf")})
    with pytest.raises(LLMKitRequestError, match="non-negative"):
        client.record_usage("mock/helmsman", {"input_tokens": -2})


@pytest.mark.asyncio
async def test_arecord_usage_rides_the_same_shape_gate():
    # Both twins route one _validate_usage_shape home, so one edit
    # covers the async surface; this pin proves the route live.
    client = AsyncLLMClient(default_provider="mock", default_model="mock/helmsman")
    with pytest.raises(LLMKitRequestError, match="integer token count"):
        await client.record_usage("mock/helmsman", {"input_tokens": float("nan")})
    with pytest.raises(LLMKitRequestError, match="non-negative"):
        await client.record_usage("mock/helmsman", {"input_tokens": -1})


# -- ResponseSchema.strict: the bool refusal -----------------------------


def test_response_schema_strict_refuses_truthy_non_bool():
    # strict rides the wire as a provider's strict-mode switch; a
    # truthy 'yes' would silently escalate enforcement.
    with pytest.raises(LLMKitRequestError, match="strict must be a bool"):
        ResponseSchema(name="a", schema={"type": "object"}, strict="yes")
    with pytest.raises(LLMKitRequestError, match="strict must be a bool"):
        ResponseSchema(name="a", schema={"type": "object"}, strict=1)


# -- ToolUseBlock.provider_data: the serializable gate -------------------


def test_tool_use_provider_data_must_be_json_serializable():
    # provider_data rides the wire verbatim; a non-serializable value
    # refuses at the boundary beside the input face.
    with pytest.raises(LLMKitRequestError, match="provider_data"):
        validate_messages([
            Message(Role.ASSISTANT, [
                ToolUseBlock(
                    id="t1", name="x", input={},
                    provider_data={"bad": float("nan")},
                ),
            ]),
        ])


# -- model_resolve: the fetch_hook catch-widen ---------------------------


def test_fetch_hook_bare_exceptions_degrade_not_propagate():
    # The degrade face must not depend on the hook remembering the
    # error taxonomy: a bare RuntimeError degrades to the bundled /
    # consumer rungs (or to None) instead of escaping.
    from llmkit.model_resolve import resolve

    def _boom(model_id):
        raise RuntimeError("hook bug")

    info = resolve("mock", "helmsman", fetch_hook=_boom)
    assert info is None or info.source != "live"


# -- caching: a hook-failure degrade stays cache-less --------------------


def test_hook_failure_degrade_stays_uncached(monkeypatch):
    # A hook-failure degrade must not pin bundle-only metadata: the
    # degraded row stays out of the cache and the next resolve calls
    # the hook again (failure honesty, spec 050).
    client = LLMClient(default_provider="mock", default_model="mock/helmsman")
    import dataclasses
    from llmkit.capabilities import capabilities_of as _real_caps_of
    import llmkit.capabilities as _caps_mod

    # The real capabilities object, flipped on the one field the
    # resolve path reads: a partial double breaks the probe chain's
    # other field reads.
    _caps = dataclasses.replace(
        _real_caps_of(MockLLMProvider), supports_model_info_fetch=True
    )
    monkeypatch.setattr(_caps_mod, "capabilities_of", lambda p: _caps)
    calls: list[str] = []

    def _boom(mid):
        calls.append(mid)
        raise RuntimeError("transport down")

    client.get_provider("mock").fetch_model_info = _boom
    r1 = client._resolve_model_info("helmsman", "mock")
    assert r1 is None or r1.source != "live"
    assert client._resolved_model_info == {}
    client._resolve_model_info("helmsman", "mock")
    assert len(calls) == 2


# -- OpenAI SSE: the tool-call-delta container guard ---------------------


def test_tool_call_delta_container_refused_typed():
    from llmkit.providers.openai.sse import (
        _new_openai_stream_state,
        _process_openai_stream_line,
    )

    payload = {"choices": [{"index": 0, "delta": {"tool_calls": "nope"},
                            "finish_reason": None}]}
    state = _new_openai_stream_state("openai")
    with pytest.raises(LLMKitMalformedResponseError, match="must be a list"):
        list(_process_openai_stream_line(
            payload,
            state=state,
            partialjson_module=None,
            provider_key="openai",
        ))


# -- OpenAI convert: the tools guard -------------------------------------


def test_convert_payload_refuses_junk_and_dict_tool_shapes():
    from llmkit.providers.openai.convert import _build_payload

    with pytest.raises(LLMKitRequestError, match="tools items must be"):
        _build_payload(
            "gpt-x", [Message(Role.USER, "hi")], stream=False,
            tools=["not-a-tool"],
        )
    with pytest.raises(LLMKitRequestError, match="needs a"):
        _build_payload(
            "gpt-x", [Message(Role.USER, "hi")], stream=False,
            tools=[{"name": "ping"}],
        )
    # A well-formed dict tool rides the envelope:
    out = _build_payload(
        "gpt-x", [Message(Role.USER, "hi")], stream=False,
        tools=[{"name": "ping", "parameters": {"type": "object"}}],
    )
    assert out["tools"][0]["function"]["name"] == "ping"


# -- capability: the typed unknown-capability refusal --------------------


def test_unknown_capability_refuses_typed_not_bare():
    from llmkit.cli_helpers.capability import check_model_capability

    class _NoList:
        pass

    with pytest.raises(LLMKitRequestError, match="unknown capability"):
        check_model_capability("mock/helmsman", "zz", _NoList())


# -- estimate_request faces (still live) ---------------------------------


def test_estimate_request_faces_ride():
    with pytest.raises(LLMKitRequestError, match="every tool"):
        estimate_request(messages=[Message(Role.USER, "hi")], tools=["no"])
    with pytest.raises(LLMKitRequestError, match="format_schema"):
        estimate_request(messages=[Message(Role.USER, "hi")],
                         format_schema="nope")


# -- REPL: the debug guard on a debugless double -------------------------


def test_do_user_turn_debug_guard_on_a_debugless_double():
    # The guard line reads `debug` defensively: a test double that
    # lacks the field rides the non-debug arm instead of crashing,
    # then degrades on the no-client face per the REPL contract.
    state = SimpleNamespace(
        history=[], image_queue=[], model="mock/helmsman",
        show_usage=False, show_timing=False, temperature=None,
        max_tokens=None, stream=True, client=None,
    )
    with pytest.raises(AttributeError):
        getattr(state, "debug")
    assert do_user_turn(state, None, time.time()) is None


def test_do_user_turn_rides_the_typed_state():
    state = ReplState(
        history=[], image_queue=[], model="mock/helmsman",
        show_usage=False, show_timing=False, temperature=None,
        max_tokens=None, stream=True, client=None,
    )
    assert do_user_turn(state, None, time.time()) is None


# -- mock: the dict-shorthand five-key parity + the default parse --------


def test_canned_dict_tool_calls_keep_provider_data_and_truncated():
    # The dict-shorthand face serializes the same five-key contract as
    # the ChatResponse face -- provider_data and truncated ride the
    # round-trip too.
    mock = MockLLMProvider(
        responses={"complete": {
            "text": "ok",
            "finish_reason": "tool_calls",
            "tool_calls": [ToolCall(
                id="t1", name="ping", arguments={},
                provider_data={"sig": "abc"}, truncated=True,
            )],
        }},
    )
    resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
    assert resp.tool_calls[0].provider_data == {"sig": "abc"}
    assert resp.tool_calls[0].truncated is True


def test_default_complete_parse_keeps_usage_and_empty_raw():
    # The default body carries no mock marker: the parse falls through
    # to the default deterministic return, still delivering the faces.
    mock = MockLLMProvider()
    resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
    assert resp.text.startswith("Mock response")
    assert resp.usage["input_tokens"] == len("hi") // 3
    assert resp.raw == {}


# -- ToolChoice: the bool disable arm (still live) -----------------------


def test_toolchoice_disable_arm_ride():
    with pytest.raises(LLMKitRequestError, match="disable_parallel_tool_use"):
        ToolChoice(mode="auto", disable_parallel_tool_use="x")


# -- Tool: the name-type contract, still live ----------------------------


def test_tool_name_type_ride():
    with pytest.raises(LLMKitRequestError, match="non-empty string"):
        Tool(name=123, description="d", parameters={"type": "object"})
