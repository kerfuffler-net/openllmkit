"""Pins for: the cleartext scheme-law face, the pre_flight per-key state
forward at true old arity, the graph's open-call and answered-result edges,
the streaming-refusal input-validation and per-instance-aclose faces, the
None provider-type refusal, the single-flight retention faces, the REPL
no-client rollback, the null-text block, the onnx gate, the divisors, and
the CLI parse faces."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from llmkit import Message, Role, ToolResultBlock, ToolUseBlock
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitRequestError,
)
from llmkit.orchestration import aop_complete
from llmkit.security import _refuse_cleartext
from llmkit.providers.mock.provider import MockLLMProvider


# -- the cleartext flag relaxes the cleartext refusal, never the scheme law --

def test_cleartext_flag_never_admits_a_non_http_scheme():
    with pytest.raises(LLMKitConfigurationError, match="not a valid LLM API"):
        _refuse_cleartext(
            "ftp://api.example.com", "sk-real", allow_insecure_http=True)


def test_cleartext_no_key_endpoint_untouched_on_any_scheme():
    _refuse_cleartext(
        "ftp://api.example.com", None, allow_insecure_http=False)


def test_cleartext_flag_names_the_cleartext_risk():
    _refuse_cleartext(
        "http://api.example.com", "sk-real", allow_insecure_http=True)


# -- pre_flight: a true old-arity hook receives none of the state keys --------


def test_aop_complete_pre_flight_true_old_arity_receives_no_state_kwargs():
    calls: list[tuple] = []

    def _hook(model, messages, options, format_schema, tools, tool_choice):
        calls.append((model, len(messages)))

    async def _post(*_a, **_k):
        raise RuntimeError("stop-after-pre-flight")

    with pytest.raises(RuntimeError, match="stop-after-pre-flight"):
        asyncio.run(aop_complete(
            provider=None, model="stub/m",
            messages=[Message(Role.USER, "hi")],
            url="http://x", headers={},
            build_payload=lambda *a, **k: {},
            parse_response=lambda resp: {}, post=_post,
            seed=7, stop=["S"], reasoning="disable", output_cap=128,
            pre_flight=_hook,
        ))
    assert calls == [("stub/m", 1)]


def test_aop_complete_pre_flight_declared_keys_ride_alone():
    seen: dict[str, Any] = {}

    def _hook(model, messages, options, format_schema, tools, tool_choice,
              *, model_info, reasoning):
        seen["model_info"] = model_info
        seen["reasoning"] = reasoning
        return None

    async def _post(*_a, **_k):
        raise RuntimeError("stop-after-pre-flight")

    with pytest.raises(RuntimeError, match="stop-after-pre-flight"):
        asyncio.run(aop_complete(
            provider=None, model="stub/m",
            messages=[Message(Role.USER, "hi")],
            url="http://x", headers={},
            build_payload=lambda *a, **k: {},
            parse_response=lambda resp: {}, post=_post,
            seed=7, stop=["S"], output_cap=128,
            pre_flight=_hook,
        ))
    assert "model_info" in seen and "reasoning" in seen


# -- messages: a result may arrive only after its call (the open-call edge) ----


def test_validate_messages_refuses_a_result_without_an_open_call():
    from llmkit.messages import validate_messages

    with pytest.raises(LLMKitRequestError, match="no preceding open"):
        validate_messages([
            Message(Role.USER, "go"),
            Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="ok")]),
        ])


def test_validate_messages_refuses_a_duplicate_use_id_within_a_turn():
    from llmkit.messages import validate_messages

    with pytest.raises(LLMKitRequestError, match="duplicate tool call id"):
        validate_messages([
            Message(Role.USER, "go"),
            Message(Role.ASSISTANT, [
                ToolUseBlock(id="c1", name="f", input={}),
                ToolUseBlock(id="c1", name="f", input={}),
            ]),
        ])


def test_validate_messages_accepts_answered_tool_use_blocks():
    from llmkit.messages import validate_messages

    validate_messages([
        Message(Role.USER, "go"),
        Message(Role.ASSISTANT,
                [ToolUseBlock(id="c1", name="f", input={})]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="ok")]),
    ])


# -- the streaming-refusal options-shape face is per-call input validation ----


def test_streaming_refusal_options_shape_is_request_error():
    p = MockLLMProvider()
    with pytest.raises(LLMKitRequestError, match="options must be a dict or None"):
        p._refuse_streaming(
            options="tools", tools=None, capability="streaming",
            complete_name="complete()")


# -- the build door refuses a None provider type ------------------------------


def test_provider_type_none_refuses_typed():
    from llmkit.client import LLMClient
    from llmkit.client_config import ClientConfig

    client = LLMClient(
        config=ClientConfig(provider_configs={"x": {"type": None}}))
    with pytest.raises(LLMKitConfigurationError, match="must be a string"):
        client.get_provider("x")


# -- the aclose join event starts per instance --------------------------------


def test_async_instance_starts_with_its_own_aclose_join_event():
    from llmkit.client import AsyncLLMClient

    client = AsyncLLMClient(default_provider="mock")
    assert "_aclose_done" in client.__dict__


# -- the resolved-row single-flight stays in the map (long-lived) -------------


def test_resolve_single_flight_retains_pair_lock_after_success():
    from llmkit.client import LLMClient

    client = LLMClient(default_provider="mock")
    # The single-flight lock is long-lived per pair (never popped):
    # after the row's answer rides back out, the pair's lock stays in
    # the map, and a next resolve finds the cached row at the
    # top-level check before it ever reaches the flight.
    row = client.resolve_model_info("helmsmodel")
    assert tuple(client._resolve_inflight) == (("mock", "helmsmodel"),)
    assert client.resolve_model_info("helmsmodel") is row


def test_resolve_single_flight_retains_pair_lock_on_a_hook_failure(
    monkeypatch,
):
    import llmkit.model_resolve

    from llmkit.client import LLMClient
    from llmkit.model_info import ModelInfo

    client = LLMClient(default_provider="mock")
    # The single-flight lock is long-lived per pair (never popped):
    # a failing resolve leaves its lock in the map and hands the
    # attempt to the next caller, who retries through the same lock
    # (nothing caches a degraded row, so no failure face lingers).
    def _boom(*_a, **_k):
        raise RuntimeError("hooks-failure-face")

    monkeypatch.setattr(llmkit.model_resolve, "resolve_outcome", _boom)
    with pytest.raises(RuntimeError, match="hooks-failure-face"):
        client._resolve_model_info("helmsmodel")
    assert tuple(client._resolve_inflight) == (("mock", "helmsmodel"),)

    row_2 = ModelInfo(id="helmsmodel", provider="mock",
                      context_window=131_072)
    monkeypatch.setattr(
        llmkit.model_resolve, "resolve_outcome",
        lambda *_a, **_k: llmkit.model_resolve.ResolveOutcome(
            info=row_2, degraded=False),
    )
    # The served face is asserted by value: the resolved-row cache
    # serves private copies (the private-copy law).
    served = client._resolve_model_info("helmsmodel")
    assert served.id == "helmsmodel" and served.provider == "mock"


def test_repl_no_client_turn_rolls_back_the_queued_message(capsys):
    from types import SimpleNamespace

    from llmkit.cli_helpers.repl import do_user_turn

    state = SimpleNamespace(
        model=None, client=None, history=["s1", "queued"],
        temperature=None, max_tokens=None)
    do_user_turn(state, retries=3, t0=0.0)
    # Exactly one pop: the queued user message rolls back, the prior
    # turn's row stays (a double pop reads the [] face and hides it).
    assert state.history == ["s1"]
    assert "no client" in capsys.readouterr().err


# -- the onnx io-param element gate -------------------------------------------


def test_onnx_io_param_list_elements_refuse_bad_members():
    from llmkit.providers.onnx.embed_io import _require_param

    with pytest.raises(LLMKitConfigurationError, match="entries must be"):
        _require_param(
            {"mean": ["a", "b"]}, "mean", list,
            "image_resize_normalize", of=(int, float))
    with pytest.raises(LLMKitConfigurationError, match="must be list"):
        _require_param(
            {"mean": True}, "mean", list, "image_resize_normalize")


# -- the output-cap divisors are named divisors -------------------------------


def test_output_cap_divisors_named_and_old_names_gone():
    import llmkit.output_cap as oc

    assert oc.WINDOW_CAP_DIVISOR == 10
    assert oc.HALF_WINDOW_DIVISOR == 2
    assert not hasattr(oc, "WINDOW_CAP_FRACTION")
    assert not hasattr(oc, "HALF_WINDOW_FRACTION")


# -- the CLI parse faces: the silent face delegates, the reason face answers --


def test_parse_provider_model_silent_and_reason_faces():
    from llmkit.cli_helpers.model_parsing import (
        parse_provider_model,
        parse_provider_model_with_reason,
    )

    assert parse_provider_model("not a model at all") == ("", "")
    pair, reason = parse_provider_model_with_reason("not a model at all")
    assert pair == ("", "")
    assert reason


# -- anthropic: a null text block rides the empty string ----------------------


def test_anthropic_null_text_block_rides_empty_string():
    from llmkit.providers.anthropic.convert import _anthropic_response_to_chat

    resp = _anthropic_response_to_chat("anthropic", "m", {
        "content": [{"type": "text", "text": None}],
    })
    assert resp.text == ""
    assert resp.model == "m"
    assert resp.provider == "anthropic"
