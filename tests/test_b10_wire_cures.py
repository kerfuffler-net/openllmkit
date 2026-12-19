"""The openai-family wire cures, pinned: both wires refuse the
reasoning-era stop typed, both Responses streams validate before the
payload build, the output-cap law is one replace law across the wires,
the json_object warn is honest on both wires, and the degrade seam
reads the provider's own declaration."""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
from unittest.mock import MagicMock

import pytest

from llmkit import Message, Role
from llmkit.errors import LLMKitRequestError
from llmkit.request import CompletionRequest
from llmkit.providers.openai.provider import OpenAIProvider
from llmkit.providers.openai_responses.provider import OpenAIResponsesProvider

_MESSAGES = [Message(Role.USER, "hi")]


def _bare_responses_provider():
    provider = OpenAIResponsesProvider.__new__(OpenAIResponsesProvider)
    provider.base_url = "http://x"
    provider._transport = MagicMock()
    return provider


# -- the Responses streams validate before the payload build ---------------


def test_responses_stream_validates_before_the_payload_build(monkeypatch):
    import llmkit.providers.openai_responses.provider as mod

    provider = _bare_responses_provider()
    payload_spy = MagicMock()
    monkeypatch.setattr(mod, "_build_responses_payload", payload_spy)
    req = CompletionRequest("gpt-5", [])
    with pytest.raises(
        LLMKitRequestError,
        match=re.escape("complete_stream() requires at least one message"),
    ):
        list(provider.complete_stream(req))
    # The typed refusal fired before ANY payload build: the provider
    # level (not the skeleton's entry check) is the ordering face.
    payload_spy.assert_not_called()
    provider._transport.client.assert_not_called()


def test_responses_astream_validates_before_the_payload_build(monkeypatch):
    import llmkit.providers.openai_responses.provider as mod

    provider = _bare_responses_provider()
    payload_spy = MagicMock()
    monkeypatch.setattr(mod, "_build_responses_payload", payload_spy)
    req = CompletionRequest("gpt-5", [])

    async def run():
        out = []
        async for chunk in provider.acomplete_stream(req):
            out.append(chunk)
        return out

    with pytest.raises(
        LLMKitRequestError,
        match=re.escape("acomplete_stream() requires at least one message"),
    ):
        asyncio.run(run())
    payload_spy.assert_not_called()
    # This wire opens the transport through the ASYNC client.
    provider._transport.async_client.assert_not_called()


# -- the degrade seam reads the provider's own declaration -----------------


def test_vllm_degrade_seam_reads_the_declaration():
    from llmkit.providers.vllm.provider import VllmProvider

    provider = VllmProvider.__new__(VllmProvider)
    assert provider.capabilities.reasoning_text is True
    note = provider._degraded_reasoning_note(
        CompletionRequest("m", _MESSAGES, include_reasoning=True)
    )
    # A text-carrying wire degrades nothing: the note's face is the
    # degradation of an un-honored ask.
    assert note is None


def test_responses_degrade_seam_serves_by_inheritance():
    # The per-wire override is gone: the seam is the openai ABC's one
    # body, and its declaration read alone answers the Responses wire.
    assert (
        OpenAIResponsesProvider._degraded_reasoning_note
        is OpenAIProvider._degraded_reasoning_note
    )
    source = inspect.getsource(OpenAIResponsesProvider)
    assert "_degraded_reasoning_note" not in source
    provider = _bare_responses_provider()
    note = provider._degraded_reasoning_note(
        CompletionRequest("gpt-5", _MESSAGES, include_reasoning=True)
    )
    assert note is None


def test_chat_wire_still_degrades_with_the_note():
    provider = OpenAIProvider.__new__(OpenAIProvider)
    assert provider.capabilities.reasoning_text is False
    note = provider._degraded_reasoning_note(
        CompletionRequest("gpt-4o", _MESSAGES, include_reasoning=True)
    )
    assert note is not None and "not honored" in note


# -- the honest json_object warn on the Responses wire ---------------------


def test_responses_json_object_warns(caplog):
    from llmkit.providers.openai_responses.convert_responses import (
        _format_schema_to_text_format,
    )

    with caplog.at_level(logging.WARNING):
        out = _format_schema_to_text_format(
            {"type": "object", "properties": {}}
        )
    assert out == {"type": "json_object"}
    assert any(
        "does not enforce the schema body" in r.message
        for r in caplog.records
    )
    # A falsy body stays silent -- the chat twin's firing condition.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        out2 = _format_schema_to_text_format({})
    assert out2 == {"type": "json_object"}
    assert not any(
        "does not enforce the schema body" in r.message
        for r in caplog.records
    )
