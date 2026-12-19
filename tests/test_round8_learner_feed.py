"""The learner is opt-in and learns from the requests consumers really send.

Default OFF (process-wide switch). Tool schemas, tool-use input, tool-result text and response schemas
count (serialized to text, estimated with the same estimator); images stay skipped; streaming feeds on a
clean finish carrying usage; the cache-bucket skip is gone (input_tokens is the TOTAL input on every
provider). ``estimate_request`` is the one function the engine and consumers share for the raw number.
"""
from __future__ import annotations

import asyncio
import subprocess
import sys

import pytest

from llmkit import (
    AsyncLLMClient, ChatResponse, ClientConfig, ImageBlock, LLMClient, Message, ResponseSchema, Role,
    StreamChunk, TextBlock, Tool, ToolResultBlock, ToolUseBlock,
)
from llmkit.density import estimate_request, estimate_tokens, learned_scale, record_actual, reset_learning, seed_scale, set_learning

MODEL = "claude-zz"
LONG = "The quick brown fox jumps over the lazy dog. " * 40
MSGS = [Message(Role.USER, LONG)]
TOOLS = [Tool(name="lookup", description="Look a thing up in the registry by key.",
              parameters={"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]})]
SCHEMA = ResponseSchema(name="answer", schema={"type": "object", "properties": {"a": {"type": "string"}}})


@pytest.fixture(autouse=True)
def _learning_on():
    set_learning(True)
    yield
    set_learning(False)


def test_learning_is_off_by_default_in_a_fresh_process():
    code = "from llmkit.density import record_actual; print(record_actual('zz-model', 100, 200))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_record_actual_does_not_record_while_disabled_and_enabling_later_starts_empty():
    set_learning(False)
    assert record_actual("zz-model", 100, 200) is False
    set_learning(True)
    assert learned_scale("zz-model") is None


def test_text_only_request_equals_the_plain_estimate():
    # the estimate tags roles (spec 020): compare against the tagged text
    assert estimate_request(MSGS).tokens == estimate_tokens("USER: " + LONG).tokens


def test_tools_schema_and_blocks_are_counted():
    base = estimate_request(MSGS).tokens
    assert estimate_request(MSGS, tools=TOOLS).tokens > base
    assert estimate_request(MSGS, format_schema=SCHEMA).tokens > base
    assert estimate_request(MSGS, format_schema={"type": "object", "properties": {"b": {"type": "string"}}}).tokens > base
    use = Message(Role.ASSISTANT, [ToolUseBlock(id="1", name="lookup", input={"key": "alpha beta gamma delta " * 10})])
    # The boundary validates the message
    # graph, so the result fixture carries a well-formed pair (call in
    # the assistant turn, result after it) -- a bare result with no
    # preceding call is refused at the boundary now.
    res = Message(Role.TOOL, [ToolResultBlock(tool_call_id="1", content="result text " * 40)])
    # The pair face carries the counting claim: a bare open call
    # refuses at the boundary the same way a bare result does.
    assert estimate_request(MSGS + [use, res]).tokens > base

    from llmkit.errors import LLMKitRequestError

    with pytest.raises(LLMKitRequestError, match="no matching ToolResultBlock"):
        estimate_request(MSGS + [use])


def test_images_are_ignored_by_the_estimate():
    img = Message(Role.USER, [TextBlock(LONG), ImageBlock(data=b"\x89PNG" * 500)])
    assert estimate_request([img]).tokens == estimate_tokens("USER: " + LONG).tokens


def test_model_and_scale_arguments_behave_like_estimate_tokens():
    assert estimate_request(MSGS, model="anthropic/claude-sonnet-4-5").confidence == \
        estimate_tokens(LONG, "anthropic/claude-sonnet-4-5").confidence
    assert estimate_request(MSGS, density_scale=2.0).tokens == estimate_tokens("USER: " + LONG, density_scale=2.0).tokens


class _Prov:
    provider_key = "anthropic"

    def __init__(self, usage, fail_after=None):
        self.usage = usage
        self.fail_after = fail_after

    def complete(self, request):
        model = request.model
        return ChatResponse(text="ok", raw={}, model=model, provider="anthropic", usage=self.usage)

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)

    def _chunks(self):
        yield StreamChunk(text="a", raw={})
        if self.fail_after:
            raise RuntimeError("boom")
        yield StreamChunk(text="b", raw={}, final=True, finish_reason="stop", usage=self.usage)

    def complete_stream(self, request):
        yield from self._chunks()

    async def acomplete_stream(self, request):
        for c in self._chunks():
            yield c

    def close(self):
        pass


def _cfg():
    return ClientConfig(default_provider="anthropic", default_model=f"anthropic/{MODEL}")


def _client(prov, cls=LLMClient):
    c = cls(config=_cfg())
    c.swap_provider("anthropic", prov)
    return c


def _fed(raw, usage_extra=None):
    """Seed 1.0, run a call whose actual is 2x the raw estimate, return the learned scale."""
    reset_learning()
    seed_scale(MODEL, 1.0)
    return {"input_tokens": raw * 2, **(usage_extra or {})}


def test_complete_with_tools_and_a_schema_feeds_the_learner():
    raw = estimate_request(MSGS, tools=TOOLS, format_schema=SCHEMA).tokens
    c = _client(_Prov(_fed(raw)))
    c.complete(MSGS, tools=TOOLS, format_schema=SCHEMA)
    assert learned_scale(MODEL) > 1.0


def test_cache_usage_no_longer_skips_the_pair():
    raw = estimate_request(MSGS).tokens
    c = _client(_Prov(_fed(raw, {"cached_input_tokens": 50, "cache_creation_input_tokens": 10})))
    c.complete(MSGS)
    assert learned_scale(MODEL) > 1.0


def test_an_image_request_is_skipped():
    raw = estimate_request(MSGS).tokens
    c = _client(_Prov(_fed(raw)))
    c.complete([Message(Role.USER, [TextBlock(LONG), ImageBlock(data=b"x" * 100)])])
    assert learned_scale(MODEL) == 1.0


def test_the_engine_and_a_consumer_compute_the_same_raw_number():
    raw = estimate_request(MSGS, tools=TOOLS).tokens
    c = _client(_Prov(_fed(raw)))
    c.complete(MSGS, tools=TOOLS)
    from_engine = learned_scale(MODEL)
    reset_learning()
    seed_scale(MODEL, 1.0)
    assert record_actual(MODEL, estimate_request(MSGS, tools=TOOLS).tokens, raw * 2)
    assert learned_scale(MODEL) == from_engine


def test_sync_stream_feeds_on_a_clean_finish_with_usage():
    raw = estimate_request(MSGS, tools=TOOLS).tokens
    c = _client(_Prov(_fed(raw)))
    list(c.complete_stream(MSGS, tools=TOOLS))
    assert learned_scale(MODEL) > 1.0


def test_sync_stream_that_errors_midway_does_not_feed():
    raw = estimate_request(MSGS).tokens
    c = _client(_Prov(_fed(raw), fail_after=True))
    with pytest.raises(Exception):
        list(c.complete_stream(MSGS))
    assert learned_scale(MODEL) == 1.0


def test_async_stream_feeds_on_a_clean_finish_with_usage():
    raw = estimate_request(MSGS).tokens
    c = _client(_Prov(_fed(raw)), AsyncLLMClient)

    async def go():
        async for _ in c.acomplete_stream(MSGS):
            pass
    asyncio.run(go())
    assert learned_scale(MODEL) > 1.0


def test_async_complete_feeds_too():
    raw = estimate_request(MSGS, tools=TOOLS).tokens
    c = _client(_Prov(_fed(raw)), AsyncLLMClient)
    asyncio.run(c.acomplete(MSGS, tools=TOOLS))
    assert learned_scale(MODEL) > 1.0


def test_disabled_learning_feeds_nothing_through_the_engine():
    raw = estimate_request(MSGS).tokens
    c = _client(_Prov(_fed(raw)))
    set_learning(False)
    c.complete(MSGS)
    set_learning(True)
    assert learned_scale(MODEL) == 1.0
