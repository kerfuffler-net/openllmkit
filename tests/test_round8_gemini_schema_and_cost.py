"""Live-matrix defects on Gemini: schema key + thought-token cost.

1. Strict structured output: responseSchema rejects `additionalProperties`
   (live HTTP 400, 'Unknown name additionalProperties'); responseJsonSchema
   accepts full JSON Schema (live 200 on gemini-3.5-flash and 3.8-flash).
2. Cost: Gemini's candidatesTokenCount EXCLUDES thought tokens
   (live: prompt 14, candidates 3, thoughts 221, total 238) but thoughts
   are billed at the output rate. compute_cost must bill them; providers
   whose output_tokens already include thinking report thoughts as None.
"""
from __future__ import annotations

from llmkit import Message, Role
from llmkit.pricing import compute_cost
from llmkit.providers.gemini.convert import _build_chat_payload
from llmkit.types import ResponseSchema

MSGS = [Message(Role.USER, "hi")]
SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
    "additionalProperties": False,
}


def test_strict_schema_uses_responseJsonSchema():
    p = _build_chat_payload(
        "gemini-3.5-flash", MSGS,
        format_schema=ResponseSchema(name="x", strict=True, schema=SCHEMA))
    gc = p["generationConfig"]
    assert gc["responseMimeType"] == "application/json"
    assert "responseSchema" not in gc
    assert gc["responseJsonSchema"]["properties"] == {"n": {"type": "integer"}}


def test_nonstrict_schema_uses_responseJsonSchema_too():
    p = _build_chat_payload(
        "gemini-3.5-flash", MSGS,
        format_schema=ResponseSchema(name="x", strict=False, schema=SCHEMA))
    gc = p["generationConfig"]
    assert "responseSchema" not in gc and "responseJsonSchema" in gc


def test_mime_only_when_no_schema_body():
    p = _build_chat_payload("gemini-3.5-flash", MSGS, format_schema=None)
    assert "responseJsonSchema" not in p.get("generationConfig", {})


from llmkit.pricing import ModelPricing
PRICES = ModelPricing(input_per_million=1.0, output_per_million=10.0)   # $/M in, out


def test_no_thoughts_cost_unchanged():
    u = {"input_tokens": 14, "output_tokens": 3}
    assert compute_cost(PRICES, u) == (14 * 1.0 + 3 * 10.0) / 1e6


def test_openai_reasoning_tokens_are_not_double_billed():
    # completion_tokens already includes reasoning tokens on OpenAI
    u = {"input_tokens": 19, "output_tokens": 266, "reasoning_tokens": 256}
    assert compute_cost(PRICES, u) == (19 * 1.0 + 266 * 10.0) / 1e6
