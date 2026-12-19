"""Spec 110 pins: normalized reasoning -- the request axis, the
response axis, the refusal, and the backward-compat seams."""
import pytest

from llmkit.providers.ollama.payload import _build_chat_payload
from llmkit.messages import Message


def _msgs():
    return [Message(role="user", content="hi")]


def test_ollama_think_rides_top_level():
    """THE wire pin (live-verified): `think` is a
    TOP-LEVEL field -- inside options the server silently ignores
    it (the bug class spec 110 kills)."""
    p = _build_chat_payload("kimi", _msgs(), stream=False, reasoning="on")
    assert p.get("think") is True
    assert "think" not in (p.get("options") or {})


def test_ollama_reasoning_none_absent():
    """Backward compat: no reasoning -> no think field at all."""
    p = _build_chat_payload("kimi", _msgs(), stream=False)
    assert "think" not in p


def test_ollama_parser_carries_thinking():
    """message.thinking -> ChatResponse.reasoning (honest None)."""
    from llmkit.providers.ollama.convert import _ollama_response_to_chat
    r = _ollama_response_to_chat("ollama", "m",
                                 {"message": {"content": "a", "thinking": "deliberate"}})
    assert r.reasoning == "deliberate"
    r2 = _ollama_response_to_chat("ollama", "m", {"message": {"content": "a"}})
    assert r2.reasoning is None


def test_mock_refuses_reasoning_loud():
    """Fail-loud: a provider that declares no reasoning support refuses,
    never a silently-ignored knob."""
    import llmkit
    c = llmkit.LLMClient(config=llmkit.ClientConfig(
        default_provider="mock", default_model="mock/test"))
    with pytest.raises(Exception) as e:
        c.complete(_msgs(), reasoning=True)
    assert "reasoning" in str(e.value) or "NotSupported" in type(e.value).__name__


def test_no_axes_backward_compat():
    """Plain calls never see the new kwargs: a signature without
    the parameters works unchanged (the 208-failure lesson)."""
    from llmkit.client_engine import _CompleteOp
    op = _CompleteOp(model=None, messages=_msgs())
    assert op.reasoning is None and op.include_reasoning is None


def test_structured_output_guard_states():
    """Spec 110 structured-output pins: the three override states,
    the fixed cloud-tag check, and the strict-schema wire shape."""
    from llmkit.providers.ollama.provider import (
        _check_cloud_structured_output, _is_cloud_model)
    from llmkit.errors import LLMKitNotSupportedError
    schema = {"type": "object",
              "properties": {"a": {"type": "integer"}},
              "required": ["a"]}
    # the live tag convention is :cloud; both forms accepted
    assert _is_cloud_model("glm-5.2:cloud")
    assert _is_cloud_model("gpt-oss:120b-cloud")
    assert not _is_cloud_model("qwen3.8")
    # undeclared cloud model + schema: loud refusal, override taught
    with pytest.raises(LLMKitNotSupportedError) as ei:
        _check_cloud_structured_output("glm-5.2:cloud", schema)
    assert "structured_output=True" in str(ei.value)
    # NO cloud model is declared (the clean probe:
    # glm-5.3/minimax-m3/kimi-k2.7 all silently IGNORE format when
    # the prompt itself doesn't ask for JSON -- the morning probe
    # was confounded by prompt-side JSON instructions). Every
    # cloud model refuses without the override.
    with pytest.raises(LLMKitNotSupportedError):
        _check_cloud_structured_output("glm-5.3:cloud", schema)
    # consumer override: rides regardless of metadata
    _check_cloud_structured_output("glm-5.2:cloud", schema,
                                   structured_output_override=True)


def test_strict_schema_rides_as_dict():
    """strict=True maps to the grammar-enforced schema dict; the
    live probe proved glm-5.3:cloud honors it."""
    from llmkit.providers.ollama.convert import _format_schema_to_ollama
    from llmkit.types import ResponseSchema
    body = {"type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"]}
    out = _format_schema_to_ollama(ResponseSchema(name="x", strict=True,
                                                  schema=body))
    assert out == body
