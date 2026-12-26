"""OpenAI and vllm share one converter/SSE path; deltas are ProtocolProfile data."""
import dataclasses
import json

import pytest

from llmkit import Message, Role
from llmkit.errors import LLMKitRequestError
from llmkit.providers.openai.convert import _build_complete_payload, _validate_options
from llmkit.providers.openai.profile import OPENAI_PROFILE, VLLM_PROFILE, ProtocolProfile
from llmkit.providers.openai.sse import (
    _new_openai_stream_state,
    _openai_stream_step,
)
from llmkit.stream_pump import SSEState, _process_sse_line

M = [Message(Role.USER, "hi")]


def test_profile_is_frozen_data():
    assert dataclasses.is_dataclass(ProtocolProfile)
    with pytest.raises(dataclasses.FrozenInstanceError):
        OPENAI_PROFILE.label = "x"  # type: ignore[misc]


def test_default_profile_is_openai_and_payload_is_unchanged():
    a = _build_complete_payload("gpt-4o", M)
    b = _build_complete_payload("gpt-4o", M, profile=OPENAI_PROFILE)
    assert a == b


def test_error_label_top_k_hint_and_profile_allowance():
    # per-call input validation.
    with pytest.raises(LLMKitRequestError, match="for OpenAI") as e:
        _validate_options({"top_k": 3}, profile=OPENAI_PROFILE)
    assert "Hint" in str(e.value)
    # [spec 112]: the vllm wire accepts top_k; the profile carries it
    # and the validator forwards it verbatim.
    assert _validate_options({"top_k": 3}, profile=VLLM_PROFILE)["top_k"] == 3


def test_dual_cap_refusal_names_the_profile_label():
    both = {"max_tokens": 1, "max_completion_tokens": 2}
    with pytest.raises(LLMKitRequestError, match="^OpenAI:"):
        _validate_options(both, profile=OPENAI_PROFILE)
    with pytest.raises(LLMKitRequestError, match="^vLLM:"):
        _validate_options(both, profile=VLLM_PROFILE)


def _run(profile, delta, **kw):
    state = _new_openai_stream_state(profile.provider_key)
    sse_state = SSEState()
    frame = "data: " + json.dumps({"choices": [{"delta": delta}]})
    events = list(_process_sse_line(sse_state, frame, profile.provider_key))
    events += list(_process_sse_line(sse_state, "", profile.provider_key))
    return list(_openai_stream_step(
        events[-1], state=state, partialjson_module=None,
        provider_key=profile.provider_key, profile=profile, **kw))


def test_reasoning_fields_precedence_and_strip_law():
    d = {"reasoning": "a", "reasoning_content": "b"}
    assert _run(VLLM_PROFILE, d, reasoning_declared=True)[0].reasoning == "a"
    out = _run(VLLM_PROFILE, {"reasoning_content": "b"}, reasoning_declared=True)
    assert out[0].reasoning == "b"
    assert _run(VLLM_PROFILE, d, reasoning_declared=True, include_reasoning=False) == []
    assert _run(VLLM_PROFILE, d, reasoning_declared=False) == []


def test_openai_profile_never_surfaces_reasoning_text():
    out = _run(OPENAI_PROFILE, {"content": "x", "reasoning": "r"}, reasoning_declared=True)
    assert [c.text for c in out] == ["x"] and out[0].reasoning is None
