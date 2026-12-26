"""Dedicated live cases for the OpenAI Responses wire (provider openai-responses).

The wire's own faces, beyond the generic smoke: the wire result type with its
echo faces (``response_id``, ``store``), the state face (the stored row replayed
via ``previous_response_id``), the typed refusal of the chat-only ``stop`` knob,
structured output on the wire's text.format face, and the SSE stream to a final
chunk. Assertions are on shape and invariants, never on model wording. Runs on
demand with ``pytest -m live`` (spends real tokens); it rides the suite's
discovery, flake, budget and per-run receipt laws through the wire_ctx fixture
(see conftest.py).
"""
from __future__ import annotations

import pytest

from llmkit import Message, ResponseSchema, Role, parse_json
from llmkit.errors import LLMKitRequestError
from llmkit.providers.openai_responses.parse_responses import ResponsesResult

pytestmark = pytest.mark.live

FINISH = {'stop', 'length', 'tool_calls', 'content_filter'}
SAY_HI = [Message(Role.USER, 'Reply with the single word: pong')]
SCHEMA = ResponseSchema(
    name='city', strict=True,
    schema={'type': 'object', 'properties': {'city': {'type': 'string'}, 'country': {'type': 'string'}},
            'required': ['city', 'country'], 'additionalProperties': False},
)
FV_COLOR = ResponseSchema(
    name='favorite_color', strict=True,
    schema={'type': 'object', 'properties': {'favorite_color': {'type': 'string'}},
            'required': ['favorite_color'], 'additionalProperties': False},
)


def _usage_ok(usage) -> None:
    assert usage, 'no usage block'
    assert isinstance(usage.get('input_tokens'), int) and usage['input_tokens'] > 0
    assert isinstance(usage.get('output_tokens'), int) and usage['output_tokens'] >= 0


def test_the_wire_result_carries_its_faces(wire_ctx):
    r = wire_ctx.complete(SAY_HI, options={'store': True})
    assert isinstance(r, ResponsesResult)
    assert r.response_id
    assert r.store is True
    assert r.finish_reason in FINISH
    _usage_ok(r.usage)


def test_the_state_face_replays_the_prior_turn(wire_ctx):
    r1 = wire_ctx.complete(
        [Message(Role.USER, 'My favorite color is blue. Remember it for the next turn.')],
        options={'store': True})
    assert r1.finish_reason in FINISH and r1.response_id
    r2 = wire_ctx.complete(
        [Message(Role.USER, 'What is my favorite color? Answer with one word.')],
        options={'previous_response_id': r1.response_id, 'store': True},
        format_schema=FV_COLOR)
    # The linkage itself is the invariant: the wire accepted the stored id and
    # returned a fresh one; the follow-up answers through the schema face.
    assert r2.finish_reason in FINISH
    assert r2.response_id and r2.response_id != r1.response_id
    data = parse_json(r2.text).data
    assert isinstance(data.get('favorite_color'), str) and data['favorite_color']


def test_the_chat_only_knobs_refuse_typed(wire_ctx):
    with pytest.raises(LLMKitRequestError):
        wire_ctx.complete(SAY_HI, stop=['KEEP'])


def test_structured_output_rides_the_wire(wire_ctx):
    r = wire_ctx.complete(
        [Message(Role.USER, 'Name the capital of France and its country.')],
        format_schema=SCHEMA)
    data = parse_json(r.text).data
    assert isinstance(data.get('city'), str) and isinstance(data.get('country'), str)


def test_the_wire_streams_to_a_final_chunk(wire_ctx):
    chunks = wire_ctx.stream(SAY_HI, options={'max_tokens': 128})
    assert chunks and chunks[-1].final
    assert ''.join(c.text for c in chunks).strip()
    assert chunks[-1].finish_reason in FINISH
    _usage_ok(chunks[-1].usage)
