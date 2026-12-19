"""Live floor-mechanism cases for the min-output floor arc (@r6204; specs 050/116).

The Responses wire lifts an ask below its documented floor (16) and warns; an
at/above ask rides verbatim; the chat wire reads no floor. Assertions are on
shape and the llmkit log, never on model wording. Run with
``pytest -m live tests/live`` (spends real tokens; OPENAI_API_KEY gates it).
"""
from __future__ import annotations

import io
import logging
import os
import time

import pytest

from llmkit import (
    ClientConfig, LLMClient, LLMKitAuthError, LLMKitProviderError,
    LLMKitQuotaError, LLMKitRateLimitError, LLMKitStreamError,
    LLMKitStreamTimeoutError, Message, Role,
)
from llmkit.model_info import get_lookup

pytestmark = pytest.mark.live

FINISH = {'stop', 'length', 'tool_calls', 'content_filter'}
_PING = [Message(Role.USER, 'Reply with the single word: pong')]
# The full chat-exclusion filter, matching the live conftest's _NOT_CHAT: an
# aliased or non-chat row here would turn candidate selection into a false red.
_NOT_CHAT = ('codex', 'pro', 'image', 'tts', 'live', 'audio', 'embed', 'transcribe',
             'realtime', 'search', 'deep-research', 'antigravity', 'lyria', 'veo',
             'robotics', 'computer-use', 'customtools', 'nano-banana', 'omni', '-latest')
_LIFT = 'lifted to the provider floor 16 (asked 1)'
_LIFT_FRAGMENT = 'lifted to the provider floor'

LLMKIT_LOG = logging.getLogger('llmkit')


def _plain_id() -> str:
    """The cheapest current plain model id from the openai bundle (the live
    conftest's candidate faces: sorted by output price, excluded non-chat)."""
    rows = []
    for i in get_lookup('openai').iter_models():
        if i.deprecated or i.max_output_tokens is None or not i.pricing or not i.pricing.output_per_million:
            continue
        if i.capabilities.get('completion') is False or any(w in i.id for w in _NOT_CHAT):
            continue
        if i.capabilities.get('thinking'):
            continue
        rows.append(i)
    rows.sort(key=lambda i: i.pricing.output_per_million)
    if not rows:
        pytest.skip('openai bundle: no plain candidate resolved')
    return rows[0].id


class _Capture:
    """The llmkit log capture (the offline pins' face, worn for live calls);
    the level guard keeps the warning visible under any ambient config."""

    def __init__(self) -> None:
        self.stream = io.StringIO()
        self._handler = logging.StreamHandler(self.stream)
        self._level = LLMKIT_LOG.level

    def __enter__(self):
        LLMKIT_LOG.addHandler(self._handler)
        LLMKIT_LOG.setLevel(logging.DEBUG)
        return self

    def __exit__(self, *exc):
        LLMKIT_LOG.removeHandler(self._handler)
        LLMKIT_LOG.setLevel(self._level)
        return False


def _run(fn):
    """The suite's flake policy, local: rate-limit / quota / stream / stream
    timeout / 5xx retry once, then skip (live variance); a withdrawn model
    (404) skips; a 400 on the responses wire stays red — a pre-floor ask that
    reaches the vendor IS the lift not happening."""
    last: Exception | None = None
    for _ in (1, 2):
        try:
            return fn()
        except LLMKitAuthError:
            raise
        except (LLMKitRateLimitError, LLMKitQuotaError, LLMKitStreamError,
                LLMKitStreamTimeoutError) as e:
            last = e
            time.sleep(2)
        except LLMKitProviderError as e:
            status = getattr(e, 'status', None) or 0
            if status == 404 or status >= 500:
                last = e
                time.sleep(2)
            else:
                raise
    pytest.skip(f'openai: {type(last).__name__} after one retry: {str(last)[:100]}')


def _client() -> LLMClient:
    if not os.environ.get('OPENAI_API_KEY'):
        pytest.skip('openai: OPENAI_API_KEY not set')
    return LLMClient(config=ClientConfig(default_provider='openai', default_model='openai/x'))

def _usage_ok(usage) -> None:
    assert usage, 'no usage block'
    assert isinstance(usage.get('input_tokens'), int) and usage['input_tokens'] > 0
    # The floor-lifted ask must have generated: a zero-output response on a
    # floor-16 ask is the mechanism broken, not variance.
    assert isinstance(usage.get('output_tokens'), int) and usage['output_tokens'] > 0
    assert isinstance(usage.get('output_tokens'), int) and usage['output_tokens'] >= 0


def test_the_responses_wire_lifts_a_below_floor_ask():
    mid = _plain_id()
    print(f'floor cases: openai-responses/{mid}, openai/{mid}')
    client = _client()
    try:
        with _Capture() as cap:
            r = _run(lambda: client.complete(
                _PING, model=f'openai-responses/{mid}', options={'max_output_tokens': 1}))
        assert r.finish_reason in FINISH, f'a pre-floor ask must be served, got {r.finish_reason}'
        stream = cap.stream.getvalue()
        assert _LIFT in stream, f'the lift must warn {stream!r}'
        assert _LIFT_FRAGMENT not in stream.replace(_LIFT, ''), 'a second lift on one call'
        _usage_ok(r.usage)
    finally:
        client.close()


def test_an_at_floor_ask_rides_without_a_lift():
    mid = _plain_id()
    client = _client()
    try:
        with _Capture() as cap:
            r = _run(lambda: client.complete(
                _PING, model=f'openai-responses/{mid}', options={'max_output_tokens': 128}))
        assert r.finish_reason in FINISH
        assert _LIFT_FRAGMENT not in cap.stream.getvalue(), 'no lift for an at/above ask'
    finally:
        client.close()


def test_the_chat_wire_reads_no_floor():
    mid = _plain_id()
    client = _client()
    try:
        with _Capture() as cap:
            r = _run(lambda: client.complete(
                _PING, model=f'openai/{mid}', options={'max_tokens': 1}))
        assert r.finish_reason in FINISH
        assert _LIFT_FRAGMENT not in cap.stream.getvalue(), 'the chat wire reads no floor'
    finally:
        client.close()
