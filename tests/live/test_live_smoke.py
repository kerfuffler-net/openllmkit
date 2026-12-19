"""Live smoke cases (plan: plans/2026-10-18_v1_finish_plan.md; current_state item 0).

Each case pins a behavior we were burned by, against real provider calls. Assertions are on shape and
invariants, never on model wording. Run on demand: ``pytest -m live tests/live``. See conftest.py for the
model resolution, the flake policy and the per-run receipt.
"""
from __future__ import annotations

import asyncio
import logging
import struct
import zlib

import pytest

from llmkit import (
    EMBED_CAPABILITY, ImageBlock, Message, LLMKitNotSupportedError, LLMKitProviderError, LLMKitRateLimitError,
    ResponseSchema, Role, TextBlock, Tool, ToolResultBlock, ToolUseBlock, estimate_request, parse_json,
)

pytestmark = pytest.mark.live

FINISH = {'stop', 'length', 'tool_calls', 'content_filter'}
SAY_HI = [Message(Role.USER, 'Reply with the single word: pong')]
LONG_ASK = [Message(Role.USER, 'Explain in great detail, over many paragraphs, how a transistor works.')]
PADDED = [Message(Role.USER, ('The quick brown fox jumps over the lazy dog near the quiet river bank. ' * 40)
                  + '\nReply with the single word: ok')]
SCHEMA = ResponseSchema(
    name='city', strict=True,
    schema={'type': 'object', 'properties': {'city': {'type': 'string'}, 'country': {'type': 'string'}},
            'required': ['city', 'country'], 'additionalProperties': False},
)
WEATHER = Tool(
    name='get_weather', description='Get the current weather for a city.',
    parameters={'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']},
)


def _png() -> bytes:
    w = h = 8
    raw = b''.join(b'\x00' + b'\xff\x00\x00' * w for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


def _usage_ok(usage) -> None:
    assert usage, 'no usage block'
    assert isinstance(usage.get('input_tokens'), int) and usage['input_tokens'] > 0
    assert isinstance(usage.get('output_tokens'), int) and usage['output_tokens'] >= 0


# -- plain call, streaming, truncation ------------------------------------------------------------

def test_plain_complete(ctx):
    r = ctx.complete(SAY_HI)
    assert r.text.strip() and r.provider == ctx.provider
    assert r.finish_reason in FINISH
    _usage_ok(r.usage)


def test_a_normal_answer_is_not_truncated_by_the_default_cap(ctx):
    r = ctx.complete(SAY_HI)
    assert r.finish_reason == 'stop'


def test_stream_ends_with_usage_and_a_final_chunk(ctx):
    chunks = ctx.stream(SAY_HI)
    assert chunks and chunks[-1].final
    assert ''.join(c.text for c in chunks).strip()
    assert chunks[-1].finish_reason in FINISH
    _usage_ok(chunks[-1].usage)


def test_a_tiny_caller_cap_truncates(ctx):
    r = ctx.complete(LONG_ASK, options={'max_tokens': 32})
    assert r.finish_reason == 'length'


def test_a_tiny_cap_on_a_thinking_model_truncates(ctx):
    # thinking tokens count against the cap on every provider: the text may legitimately be empty
    r = ctx.complete(LONG_ASK, thinking=True, options={'max_tokens': 32})
    assert r.finish_reason == 'length'


def test_an_oversize_cap_is_a_typed_provider_error_where_the_vendor_refuses(ctx):
    if ctx.provider not in ('openai', 'anthropic'):
        pytest.skip(f'{ctx.provider} accepts an oversize cap (live-probed 2026-10-17/18)')
    limit = ctx.info().max_output_tokens
    assert limit, 'the bundle row should carry a live output limit'
    with pytest.raises(LLMKitProviderError) as e:
        ctx.complete(SAY_HI, options={'max_tokens': limit * 4 + 1})
    assert e.value.status == 400


# -- reasoning, structured output, tools ---------------------------------------------------------

@pytest.mark.parametrize('level', ['off', 'max'])
def test_reasoning_levels_are_accepted(ctx, level):
    r = ctx.complete([Message(Role.USER, 'What is 2+2? Answer with one digit.')], thinking=True,
                     reasoning=level)
    assert r.finish_reason in FINISH
    _usage_ok(r.usage)
    assert r.reasoning_info is not None


def test_structured_output(ctx):
    if ctx.provider == 'ollama' and not ctx.info().capabilities.get('structured_output'):
        pytest.skip('ollama: the model row has no structured_output flag (cloud models silently ignore format)')
    r = ctx.complete([Message(Role.USER, 'Name the capital of France and its country.')], format_schema=SCHEMA)
    data = parse_json(r.text).data
    assert isinstance(data.get('city'), str) and isinstance(data.get('country'), str)


def test_tool_call_round_trip(ctx):
    msgs = [Message(Role.USER, 'Use the get_weather tool to look up the weather in Paris.')]
    r = ctx.complete(msgs, tools=[WEATHER])
    if not r.tool_calls and ctx.provider == 'ollama':
        pytest.skip('ollama: the discovered model did not call the tool')
    assert r.tool_calls, 'the model should have called the tool'
    tc = r.tool_calls[0]
    assert tc.name == 'get_weather' and isinstance(tc.arguments, dict)
    assert r.finish_reason == 'tool_calls'
    follow = msgs + [
        Message(Role.ASSISTANT, [ToolUseBlock(id=tc.id, name=tc.name, input=tc.arguments, provider_data=tc.provider_data)]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id=tc.id, content='18C and sunny')]),
    ]
    r2 = ctx.complete(follow, tools=[WEATHER])
    assert r2.text.strip() and r2.finish_reason in FINISH


def test_stream_structured_output_flag_reaches_the_provider(ctx):
    if ctx.provider != 'ollama':
        pytest.skip('the structured_output override is an Ollama knob (ruling 4)')
    # a schema on a cloud model without the flag is refused, and structured_output=True lifts the refusal
    # on the STREAMING call too (the dead-end hint that ruling 4 fixed)
    m = ctx.model()
    if not m.endswith(':cloud') and ':cloud' not in m:
        pytest.skip('ollama: the discovered model is not a cloud model')
    with pytest.raises(LLMKitNotSupportedError):
        list(ctx.client.complete_stream(SAY_HI, model=m, format_schema=SCHEMA))
    chunks = list(ctx.client.complete_stream(SAY_HI, model=m, format_schema=SCHEMA, structured_output=True))
    assert chunks and chunks[-1].final


# -- token accounting ------------------------------------------------------------------------------

def test_input_tokens_is_the_total_and_the_estimate_is_in_range(ctx):
    r = ctx.complete(PADDED)
    _usage_ok(r.usage)
    est = estimate_request(PADDED).tokens
    assert 0.4 < r.usage['input_tokens'] / est < 2.5, (r.usage['input_tokens'], est)


def test_streamed_input_tokens_match_the_non_streamed_total(ctx):
    r = ctx.complete(PADDED)
    chunks = ctx.stream(PADDED)
    a, b = r.usage['input_tokens'], chunks[-1].usage['input_tokens']
    assert abs(a - b) <= max(8, int(a * 0.15)), (a, b)


# -- other surfaces ---------------------------------------------------------------------------------

def test_vision(ctx):
    if not ctx.info().capabilities.get('vision'):
        pytest.skip(f'{ctx.model()}: no vision flag on the row')
    r = ctx.complete([Message(Role.USER, [TextBlock('What color is this image? One word.'),
                                          ImageBlock(data=_png(), media_type='image/png')])])
    assert r.text.strip() and r.finish_reason in FINISH


def test_embeddings(ctx):
    if ctx.provider == 'anthropic':
        pytest.skip('anthropic has no embeddings')
    if ctx.provider == 'ollama':
        ids = [i.id for i in ctx.client.list_models_full('ollama') if 'embed' in i.id]
    else:
        from llmkit.model_info import get_lookup
        ids = sorted(i.id for i in get_lookup(ctx.provider).iter_models()
                     if i.capabilities.get(EMBED_CAPABILITY) and not i.deprecated)
    if not ids:
        pytest.skip(f'{ctx.provider}: no embedding model resolved')
    vecs = ctx.client.embed(['hello', 'world'], model=f'{ctx.provider}/{ids[0]}')
    assert len(vecs) == 2 and len(vecs[0]) == len(vecs[1]) > 0
    assert all(isinstance(x, float) for x in vecs[0][:5])


def test_list_models_and_ping(ctx):
    assert ctx.client.list_models(ctx.provider)
    assert ctx.client.ping(ctx.provider).ok


def test_async_surface_and_the_event_loop_is_not_blocked(ctx):
    m = ctx.model()

    async def go():
        c = ctx.async_client()
        ticks = 0
        stop = False

        async def beat():
            nonlocal ticks
            while not stop:
                await asyncio.sleep(0.05)
                ticks += 1

        task = asyncio.create_task(beat())
        try:
            r = await c.acomplete(SAY_HI, model=m, options={'max_tokens': 64})
            models = await c.alist_models(provider=ctx.provider)
            ping = await c.aping(provider=ctx.provider)
        finally:
            stop = True
            await task
            await c.aclose()
        return r, models, ping, ticks

    try:
        r, models, ping, ticks = asyncio.run(go())
    except LLMKitRateLimitError as e:
        pytest.skip(f'{ctx.provider}: rate limited ({str(e)[:80]})')
    assert r.finish_reason in FINISH and models and ping.ok
    assert ticks >= 3, f'the event loop only ticked {ticks} times during three network calls'


def test_resolve_then_call_hands_the_resolved_row_to_the_cap(ctx, caplog):
    m = ctx.model()
    name = m.split('/', 1)[-1]
    caplog.set_level(logging.DEBUG, logger='llmkit.llmclient')
    ctx.complete(SAY_HI)
    first = [r.getMessage() for r in caplog.records if 'output cap' in r.getMessage()]
    # One ladder: the client resolves a row for every request, so even the first call reports a resolved source.
    assert first and 'source=resolved:' in first[-1], first
    row = ctx.client.resolve_model_info(name, provider=ctx.provider)
    if row is None:
        pytest.skip(f'{m}: the ladder resolved no row')
    caplog.clear()
    ctx.complete(SAY_HI)
    second = [r.getMessage() for r in caplog.records if 'output cap' in r.getMessage()]
    assert second and 'source=resolved:' in second[-1], second
