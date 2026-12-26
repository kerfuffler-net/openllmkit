"""The gemini hardening cure faces, pinned: usageMetadata counts ride
typed (junk is a malformed payload, never a guessed number), the
promptFeedback envelope is shape-checked, and a named structured-output
schema reaches the wire with its name riding the body's title."""

from __future__ import annotations

import pytest

from llmkit.errors import LLMKitProviderError, LLMKitRequestError
from llmkit.providers.gemini.convert import _build_generation_config
from llmkit.providers.gemini.parse import (
    _gemini_output_total,
    _prompt_block_reason,
    _usage_from_metadata,
)
from llmkit.types_schema import ResponseSchema


def test_usage_counts_ride_typed():
    # Both total faces ride typed: a string count is a malformed
    # payload, never a concatenation masquerading as a total.
    with pytest.raises(
        LLMKitProviderError, match="candidatesTokenCount"
    ):
        _gemini_output_total(
            {"candidatesTokenCount": "5", "thoughtsTokenCount": 219}, "gemini"
        )
    with pytest.raises(
        LLMKitProviderError, match="thoughtsTokenCount"
    ):
        _gemini_output_total(
            {"candidatesTokenCount": 3, "thoughtsTokenCount": [2]}, "gemini"
        )
    # bool is an int subclass: true/false would pass a plain check.
    with pytest.raises(LLMKitProviderError, match="promptTokenCount"):
        _usage_from_metadata(
            {"usageMetadata": {"promptTokenCount": True}}, "gemini"
        )
    # A well-typed negative count is its own malformed face.
    with pytest.raises(LLMKitProviderError, match="negative"):
        _gemini_output_total({"candidatesTokenCount": -5}, "gemini")


def test_usage_absent_fields_stay_honest_none():
    assert _usage_from_metadata({}, "gemini") is None
    u = _usage_from_metadata({"usageMetadata": {}}, "gemini")
    assert u["input_tokens"] is None
    assert u["output_tokens"] is None
    u2 = _usage_from_metadata(
        {"usageMetadata": {"promptTokenCount": 14, "candidatesTokenCount": 3}},
        "gemini",
    )
    assert u2["input_tokens"] == 14
    assert u2["output_tokens"] == 3
    assert u2["reasoning_tokens"] is None


def test_prompt_feedback_non_dict_refuses_typed():
    for junk in ("SAFETY", ["blocked"], 7):
        with pytest.raises(LLMKitProviderError, match="promptFeedback"):
            _prompt_block_reason({"promptFeedback": junk}, "gemini")
    # A truthy dict rides the same extraction as before.
    assert (
        _prompt_block_reason(
            {"promptFeedback": {"blockReason": "SAFETY"}}, "gemini"
        )
        == "SAFETY"
    )
    assert _prompt_block_reason({"candidates": []}, "gemini") is None


def test_named_schema_rides_its_title():
    gc = _build_generation_config(
        None,
        ResponseSchema(name="invoice", schema={"type": "object",
                                               "properties": {}}),
    )
    assert gc["responseJsonSchema"]["title"] == "invoice"
    # A plain (unnamed) dict never gains a key.
    plain = {"type": "object", "properties": {}}
    gc2 = _build_generation_config(None, plain)
    assert gc2["responseJsonSchema"] == plain
    assert "title" not in gc2["responseJsonSchema"]
    # The caller's own title wins over the schema name.
    own = {"type": "object", "title": "ours", "properties": {}}
    gc3 = _build_generation_config(
        None, ResponseSchema(name="invoice", schema=own)
    )
    assert gc3["responseJsonSchema"]["title"] == "ours"


def test_named_schema_title_law_rejects_bad_names():
    with pytest.raises(LLMKitRequestError, match="name is required"):
        ResponseSchema(name="", schema={"type": "object"})


def test_registered_block_reason_keeps_firing():
    # A new block vocabulary rides register_native (the documented
    # recovery door): the per-parse derivation keeps the typed block
    # face on the table's truth -- never an import-time snapshot
    # desynced from a runtime registration.
    import llmkit.finish_reason as fr
    from llmkit.providers.gemini.parse import _parse_response

    fr.register_native("gemini", "SAFETY_NEW", "content_filter")
    try:
        with pytest.raises(
            LLMKitProviderError,
            match="response blocked: finishReason=SAFETY_NEW",
        ):
            _parse_response(
                "gemini", "m",
                {"candidates": [{"finishReason": "SAFETY_NEW"}]},
            )
    finally:
        # The shared table restores for the rest of the suite.
        with fr._REGISTRATION_LOCK:
            fr._RAW_TABLES["gemini"].pop("SAFETY_NEW", None)
