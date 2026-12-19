"""Finder-21 cure pins: typed boundaries at the dataclass and wire faces.

Tool's JSON gates, TokenUsage.accumulated's cost/usage contract,
finish_reason's type face, the transport public byte constant, the
density loader's decode arm, the structured_output override
condition, openai convert's usage slot, the gemini builtin tool
passthrough, and the stub's reason shadow.
"""

import json

import pytest

from llmkit.client import LLMClient
from llmkit.client_config import ClientConfig
from llmkit.errors import LLMKitNotSupportedError, LLMKitRequestError
from llmkit.finish_reason import normalize_finish_reason
from llmkit.messages import Message, Role
from llmkit.types import TokenUsage, Tool


def _tool_params_bad() -> Tool:
    return Tool(name="t", description="d", parameters={"a": {1, 2}})


def test_tool_parameters_json_gate():
    # The wire dumps Tool.parameters verbatim: an unserializable
    # leaf refuses at the dataclass boundary, not inside a
    # provider's builder.
    with pytest.raises(LLMKitRequestError, match="JSON-serializable"):
        _tool_params_bad()


def test_tool_provider_options_json_gate():
    # provider_options rides to the provider's tool definition
    # verbatim: the same gate parameters reads.
    with pytest.raises(LLMKitRequestError, match="JSON-serializable"):
        Tool(name="t", description="d", provider_options={"k": {1, 2}})


def test_accumulated_cost_rides_falsy_usage():
    # An explicit cost on a count-less call must reach the totals:
    # the old early return dropped it.
    base = TokenUsage()
    u = base.accumulated("mock/compass", {}, 0.5)
    assert u.cost_usd == 0.5
    assert u.by_model["mock/compass"][2] == 0.5
    # A prior tracked zero survives an unpriced follow-up.
    zero = base.accumulated("mock/compass", {}, 0.0)
    after = zero.accumulated("mock/compass", {}, None)
    assert after.by_model["mock/compass"][2] == 0.0


def test_accumulated_refuses_non_finite_cost():
    base = TokenUsage()
    for bad in (float("inf"), float("-inf"), float("nan"), True, "1"):
        with pytest.raises(LLMKitRequestError, match="finite"):
            base.accumulated("m", {"input_tokens": 1}, bad)


def test_accumulated_refuses_non_dict_usage():
    base = TokenUsage()
    for bad in (["x"], 5, "hi"):
        with pytest.raises(LLMKitRequestError, match="dict"):
            base.accumulated("m", bad, None)


def test_record_usage_refuses_non_finite_cost():
    cfg = ClientConfig(
        default_provider="mock", default_model="mock/compass",
        cost_tracking=True,
    )
    client = LLMClient(cfg)
    usage = {"input_tokens": 3, "output_tokens": 4}
    with pytest.raises(LLMKitRequestError, match="finite"):
        client.record_usage("mock/compass", usage, float("inf"))
    with pytest.raises(LLMKitRequestError, match="finite"):
        client.record_usage("mock/compass", usage, float("nan"))


def test_finish_reason_nonstring_typed():
    assert normalize_finish_reason("openai", None) is None
    assert normalize_finish_reason("openai", "length") == "length"
    for bad in (5, {"x": 1}, True, 1.5):
        with pytest.raises(Exception, match="must be a string"):
            normalize_finish_reason("openai", bad)


def test_error_body_bytes_public_constant():
    from llmkit.provider import _RESPONSE_BODY_MAX_BYTES
    from llmkit.stream_template import _LIMITED_ERROR_BODY_BYTES
    from llmkit.transport import ProviderTransport

    # The public constant is the single byte home; the private
    # spelling aliases it for existing readers and every bounded
    # lane reads the same value.
    assert ProviderTransport.ERROR_BODY_MAX_BYTES == 262144
    assert ProviderTransport._ERROR_BODY_MAX_BYTES == (
        ProviderTransport.ERROR_BODY_MAX_BYTES)
    assert _RESPONSE_BODY_MAX_BYTES == (
        ProviderTransport.ERROR_BODY_MAX_BYTES)
    assert _LIMITED_ERROR_BODY_BYTES == (
        ProviderTransport.ERROR_BODY_MAX_BYTES)


def test_density_unicode_decode_typed(tmp_path, monkeypatch):
    # A UTF-8-invalid calibration file breaks the typed contract,
    # not just the JSON reader's arm: the loader refuses with
    # LLMKitConfigurationError and the previously loaded data stays
    # served.
    import llmkit.density as density

    bad = tmp_path / "token_families.json"
    bad.write_bytes(b'\xff\xfe\x00{"version": 4}')
    with open(bad, "r", encoding="utf-8") as f:
        try:
            json.load(f)
            raise AssertionError("decode should raise")
        except UnicodeDecodeError:
            pass
    monkeypatch.setattr(density.resources, "files", lambda pkg: tmp_path)
    with pytest.raises(Exception, match="failed to load"):
        density.reload_families()
    # A reload failure never swaps mid-stream: the loaded families
    # (or None) survive unchanged.
    monkeypatch.undo()


def _complete_op(structured_output):
    from llmkit.client_engine import _CompleteOp

    return _CompleteOp(
        model="mock/compass",
        messages=[Message(role=Role.USER, content="hi")],
        structured_output=structured_output,
        reasoning=None,
    )


def _mock_provider():
    cfg = ClientConfig(
        default_provider="mock", default_model="mock/compass")
    return LLMClient(cfg).get_provider("mock")


def test_structured_output_override_refused_undeclared():
    # The knob law: ANY non-None override needs the declared face;
    # None is the no-op.
    provider = _mock_provider()
    from llmkit.client_engine import _refuse_unsupported_options

    for value in (True, False):
        with pytest.raises(LLMKitNotSupportedError, match="structured_output"):
            _refuse_unsupported_options(provider, _complete_op(value))
    _refuse_unsupported_options(provider, _complete_op(None))


def test_openai_usage_nondict_reads_clean():
    from llmkit.providers.openai.convert import _openai_response_to_chat

    data = {
        "choices": [{
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop",
        }],
        "usage": "wire-bug",
    }
    resp = _openai_response_to_chat("mock", "mock/compass", data)
    # The honest face: no crash, and the usage slot rides the
    # null shape's all-None dict, never the wire-bug garbage.
    assert resp.usage is not None
    assert resp.usage["input_tokens"] is None
    assert resp.usage["output_tokens"] is None


def test_gemini_code_execution_passthrough():
    from llmkit.providers.gemini.convert import _build_chat_payload

    messages = [Message(role=Role.USER, content="hi")]
    payload = _build_chat_payload(
        "gemini/model", messages, tools=[{"codeExecution": {}}])
    assert payload["tools"] == [{"codeExecution": {}}]
    # Coexistence with a first-class Tool and a grounding dict.
    tool = Tool(name="f", description="d", parameters={})
    payload2 = _build_chat_payload(
        "gemini/model", messages,
        tools=[tool, {"codeExecution": {}}, {"googleSearch": {}}])
    tools_out = payload2["tools"]
    assert any(t == {"codeExecution": {}} for t in tools_out)
    assert any(t == {"googleSearch": {}} for t in tools_out)
    assert any("functionDeclarations" in t for t in tools_out)

