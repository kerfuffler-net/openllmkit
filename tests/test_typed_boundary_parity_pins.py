"""Typed-boundary + parity cure pins."""

from __future__ import annotations

import json
import time

import httpx
import pytest

import llmkit
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitRequestError,
)


def test_anthropic_stop_for_unknown_index_keeps_stream_alive():
    from llmkit.providers.anthropic.sse import _handle_content_block_stop

    open_blocks = {7: {"type": "text", "data": {}}}
    pending: list[object] = []
    # An index the stream never opened (or already closed) is
    # tolerated: nothing closes, the stream stays alive, and the
    # already-open block rides untouched.
    _handle_content_block_stop({}, open_blocks, pending, None, "anthropic")
    assert open_blocks == {7: {"type": "text", "data": {}}}
    assert pending == []
    # The matching stop still closes its block.
    _handle_content_block_stop(
        {"index": 7}, open_blocks, pending, None, "anthropic"
    )
    assert open_blocks == {}
    # A stop replaying an already-closed index stays a no-op.
    _handle_content_block_stop(
        {"index": 7}, open_blocks, pending, None, "anthropic"
    )
    assert open_blocks == {} and pending == []


def test_fetch_hook_transport_and_decode_errors_degrade_to_bundled_row(
    monkeypatch,
):
    import llmkit.model_resolve as _mr

    raises: list[str] = []

    def boom(prov, mid, **kw):
        raises.append("hit")
        if len(raises) == 1:
            raise httpx.ConnectError("boom")
        raise json.JSONDecodeError("bad", "x", 0)

    def composed(provider_key, model_name, info, **kw):
        return {"sentinel": "row"}

    monkeypatch.setattr(_mr, "resolve_outcome", boom)
    monkeypatch.setattr(_mr, "compose", composed)
    client = llmkit.LLMClient(
        config=llmkit.ClientConfig(
            default_provider="mock", default_model="mock/test"
        )
    )
    row = client._row_for_request("mock", "mock/test")
    assert row == {"sentinel": "row"}
    # The degraded row is not cached: the next call retries the fetch,
    # hits the decode face this time, and degrades the same way.
    row2 = client._row_for_request("mock", "mock/test")
    assert row2 == {"sentinel": "row"}
    assert len(raises) == 2


def test_resolve_net_covers_the_decode_and_transport_faces():
    # The real net's membership (the pin above patches the door
    # itself): every wire face degrades, and the degrade is flagged
    # on the outcome.
    from llmkit.model_resolve import resolve_outcome

    for exc in (json.JSONDecodeError("x", "y", 0),
                UnicodeDecodeError("utf-8", b"", 0, 1, "x"),
                httpx.ConnectError("x"),
                httpx.ReadTimeout("x")):
        def hook(_mid, _exc=exc):
            raise _exc

        out = resolve_outcome("openai", "m", fetch_hook=hook)
        assert out.degraded is True


def test_density_helpers_refuse_non_string_model_ids():
    from llmkit.density import bundled_scale, learned_scale

    with pytest.raises(LLMKitRequestError, match="string"):
        bundled_scale(7)
    with pytest.raises(LLMKitRequestError, match="string"):
        learned_scale(["m"])


def test_parse_json_and_configure_logging_refuse_typed():
    from llmkit.diagnostics import configure_logging
    from llmkit.json_parse import parse_json

    with pytest.raises(LLMKitRequestError, match="str"):
        parse_json(7)
    with pytest.raises(LLMKitRequestError, match="log level"):
        configure_logging("noisy")


def test_mock_provider_complete_round_trips_canned_tool_call_parity():
    from llmkit.providers.mock import MockLLMProvider
    from llmkit.request import CompletionRequest
    from llmkit.types import ChatResponse, ToolCall

    tc = ToolCall(
        id="1", name="search", arguments={"q": "x"},
        provider_data={"thought_signature": "abc"}, truncated=True,
    )
    canned = ChatResponse(
        model="mock/m", provider="mock", text="ok", tool_calls=[tc]
    )
    mock = MockLLMProvider(responses={"complete": canned})
    out = mock.complete(
        CompletionRequest(
            model="mock/m",
            messages=[llmkit.Message(llmkit.Role.USER, "hi")],
        )
    )
    got = out.tool_calls[0]
    assert got.id == "1" and got.name == "search"
    assert got.arguments == {"q": "x"}
    assert got.provider_data == {"thought_signature": "abc"}
    assert got.truncated is True


def test_inject_keeps_the_callers_schema_pristine():
    from llmkit.schema_utils import inject_additional_properties_false

    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    out = inject_additional_properties_false(schema)
    assert out is not schema
    assert out["additionalProperties"] is False
    assert "additionalProperties" not in schema
    # The caller's own explicit key -- true included -- is untouched.
    schema2 = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "additionalProperties": True,
    }
    out2 = inject_additional_properties_false(schema2)
    assert out2["additionalProperties"] is True


def test_retry_knobs_refuse_bool_and_garbage():
    from llmkit import ClientConfig

    for bad in (True, "30", 2.5):
        with pytest.raises(
            LLMKitConfigurationError, match="default_retries"
        ):
            ClientConfig(default_retries=bad).validate()
    with pytest.raises(LLMKitConfigurationError, match="retry_budget"):
        ClientConfig(retry_budget="30").validate()
    with pytest.raises(LLMKitConfigurationError, match="retry_backoff"):
        ClientConfig(retry_backoff=True).validate()


def test_cli_guard_refusal_degrades_at_both_doors(monkeypatch):
    from llmkit.cli_commands.run import cmd_complete
    from llmkit.cli_helpers.repl import do_user_turn
    from llmkit.cli_options import CompleteOptions, ProviderOptions
    from llmkit.cli_state import ReplState

    def _boom(options, model_string):
        raise LLMKitRequestError("sampling shape")

    # REPL door: the knob-shape refusal prints and skips the turn;
    # the session lives and no value rides back to the caller.
    state = ReplState(
        history=[], image_queue=[], model="ollama/llama3.2",
        show_usage=False, show_timing=False, temperature=None,
        max_tokens=None, stream=False, client=None,
    )
    monkeypatch.setattr(
        "llmkit.cli_helpers.repl.guard_sampling_params", _boom
    )
    assert do_user_turn(state, None, time.time()) is None

    # cmd_complete door: the guard refusal maps through the CLI edge
    # to the user error exit instead of ending the process.
    args = CompleteOptions(
        config=ProviderOptions(model="ollama/llava", ollama_base_url=None),
        prompt="What is 2+2?", images=[], system=None, system_file=None,
        temperature=0.0, max_tokens=None, format_schema=None,
        show_usage=False, show_timing=False, json=False, debug=False,
    )
    monkeypatch.setattr(
        "llmkit.cli_commands.run.guard_sampling_params", _boom
    )
    rc = cmd_complete(args)
    assert rc == 2
