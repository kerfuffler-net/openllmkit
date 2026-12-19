"""The client hook for the learning estimator: after a successful non-streaming
complete()/acomplete(), the client feeds (RAW estimate of the text it sent, actual input tokens)
to the in-memory learner. Skipped whenever the estimator cannot see the whole request (images,
tools, a response schema), when usage is missing, or when any cache bucket is non-zero (cache
semantics differ per provider, so those pairs are never trusted).
"""
from __future__ import annotations

import asyncio

import pytest

from llmkit import (
    AsyncLLMClient,
    ImageBlock,
    LLMClient,
    Message,
    ResponseSchema,
    Role,
    TextBlock,
    estimate_tokens,
)
from llmkit.density import learned_scale, reset_learning, set_learning
from llmkit.client_engine import _learn_from_call
from llmkit.providers.mock import MockLLMProvider

TEXT = "The quick brown fox jumps over the lazy dog. " * 40
MODEL = "mock/helmsman"


@pytest.fixture(autouse=True)
def _clean():
    reset_learning()
    set_learning(True)
    yield
    reset_learning()
    set_learning(True)


def _raw(text: str = TEXT) -> int:
    return estimate_tokens(text).tokens


def _client(mock_config, usage):
    client = LLMClient(config=mock_config)
    client.swap_provider(
        "mock",
        MockLLMProvider(responses={"complete": {"text": "ok", "model": "helmsman", "usage": usage}}),
    )
    return client


def _usage(ratio: float = 1.3, **extra):
    u = {"input_tokens": round(_raw() * ratio), "output_tokens": 5}
    u.update(extra)
    return u


def test_complete_feeds_the_learner(mock_config):
    client = _client(mock_config, _usage(1.3))
    for _ in range(30):
        client.complete([Message(Role.USER, TEXT)], model=MODEL)
    assert learned_scale("helmsman") == pytest.approx(1.3, abs=0.02)


def test_system_and_user_text_both_count(mock_config):
    client = _client(mock_config, {"input_tokens": round(_raw(TEXT + "\n" + TEXT) * 1.25), "output_tokens": 1})
    for _ in range(30):
        client.complete([Message(Role.SYSTEM, TEXT), Message(Role.USER, TEXT)], model=MODEL)
    assert learned_scale("helmsman") == pytest.approx(1.25, abs=0.03)


def test_acomplete_feeds_the_learner(mock_config):
    async def run() -> None:
        client = AsyncLLMClient(config=mock_config)
        client.swap_provider(
            "mock",
            MockLLMProvider(responses={"complete": {"text": "ok", "model": "helmsman", "usage": _usage(1.2)}}),
        )
        for _ in range(30):
            await client.acomplete([Message(Role.USER, TEXT)], model=MODEL)

    asyncio.run(run())
    assert learned_scale("helmsman") == pytest.approx(1.2, abs=0.02)


def test_image_requests_are_skipped(mock_config):
    client = _client(mock_config, _usage(1.3))
    msg = Message(Role.USER, [TextBlock(TEXT), ImageBlock(data=b"\x89PNG", media_type="image/png")])
    for _ in range(30):
        client.complete([msg], model=MODEL)
    assert learned_scale("helmsman") is None


def test_response_schema_requests_feed_the_learner(mock_config):
    # ruling 8: the response schema is part of the input the provider billed, so it counts
    client = _client(mock_config, _usage(1.3))
    rs = ResponseSchema(name="a", schema={"type": "object"}, strict=False)
    for _ in range(30):
        client.complete([Message(Role.USER, TEXT)], model=MODEL, format_schema=rs)
    assert learned_scale("helmsman") is not None


def test_learning_off_records_nothing(mock_config):
    set_learning(False)
    client = _client(mock_config, _usage(1.3))
    for _ in range(30):
        client.complete([Message(Role.USER, TEXT)], model=MODEL)
    set_learning(True)
    assert learned_scale("helmsman") is None


def test_helper_skip_rules():
    msgs = [Message(Role.USER, TEXT)]
    good = _usage(1.3)
    assert _learn_from_call("m-skip", msgs, good, tools=None, format_schema=None) is True
    # ruling 8: tool definitions and a response schema count; they are not skip reasons
    from llmkit import Tool
    tool = Tool(name="t", description="d", parameters={"type": "object"})
    assert _learn_from_call("m-skip", msgs, good, tools=[tool], format_schema=None) is True
    assert _learn_from_call("m-skip", msgs, good, tools=None, format_schema={"type": "object"}) is True
    assert _learn_from_call("m-skip", msgs, None, tools=None, format_schema=None) is False
    assert _learn_from_call("m-skip", msgs, {}, tools=None, format_schema=None) is False
    assert _learn_from_call("m-skip", msgs, {"input_tokens": None}, tools=None, format_schema=None) is False
    assert _learn_from_call("m-skip", msgs, {"input_tokens": 0}, tools=None, format_schema=None) is False
    assert _learn_from_call("m-skip", [], good, tools=None, format_schema=None) is False


@pytest.mark.parametrize("bucket", ["cached_input_tokens", "cache_creation_input_tokens"])
def test_cache_buckets_do_not_skip_the_pair(bucket):
    # ruling 8: input_tokens is the TOTAL input on every provider (cache folded at the provider seam)
    msgs = [Message(Role.USER, TEXT)]
    assert _learn_from_call("m-cache", msgs, _usage(1.3, **{bucket: 7}), tools=None, format_schema=None) is True
    assert _learn_from_call("m-cache", msgs, _usage(1.3, **{bucket: 0}), tools=None, format_schema=None) is True
    assert _learn_from_call("m-cache", msgs, _usage(1.3, **{bucket: None}), tools=None, format_schema=None) is True


def test_a_failing_learner_never_breaks_the_call(mock_config, monkeypatch):
    import llmkit.client_engine as ce

    def boom(*a, **k):
        raise RuntimeError("learner exploded")

    monkeypatch.setattr(ce, "record_actual", boom)
    client = _client(mock_config, _usage(1.3))
    resp = client.complete([Message(Role.USER, TEXT)], model=MODEL)
    assert resp.text == "ok"
