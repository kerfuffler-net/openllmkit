"""Regression pins: the ModelInfo constructor default-fills on a
private copy (a caller-held dict never gains default rows), the
stream truncation marker carries copies of the caller's tool calls
(the caller's list stays pristine), and the exact-tokens hint names
the density namespace."""

from __future__ import annotations

import pytest

from llmkit.errors import LLMKitNotSupportedError
from llmkit.model_info_parse import ModelInfo
from llmkit.providers.stub import StubProvider
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.types import ToolCall


def test_model_info_default_fill_runs_on_a_private_copy():
    caller = {"completion": True}
    info = ModelInfo(id="x", provider="p", capabilities=caller)
    assert caller == {"completion": True}  # no default rows leak
    assert info.capabilities.get("completion") is True
    assert info.capabilities.get("pdf") is False


def test_truncation_marker_carries_copies_not_caller_objects():
    lc = StreamLifecycle("openai")
    tc = ToolCall(id="c1", name="f", arguments={})
    chunk = lc.truncated_final_chunk([tc])
    assert chunk is not None
    assert chunk.truncated is True
    assert chunk.final is True
    # The marker's call is the marked copy; the caller's object is
    # untouched (it may be logged or replayed elsewhere).
    assert chunk.tool_calls[0].truncated is True
    assert tc.truncated is False


def test_exact_tokens_hint_names_the_density_namespace():
    stub = StubProvider(key="x", reason="test")
    with pytest.raises(LLMKitNotSupportedError,
                       match=r"llmkit\.density\.estimate_tokens"):
        stub.exact_tokens("hello")


def test_to_dict_carries_the_schema4_fields():
    info = ModelInfo(id="x", provider="p", reasoning_model=True,
                     sampling_deprecated=False,
                     reasoning_profile="effort")
    d = info.to_dict()
    assert d["reasoning_model"] is True
    assert d["sampling_deprecated"] is False
    assert d["reasoning_profile"] == "effort"
