"""parse_json, the one-call front door over the salvage ladder.

Success returns a ParsedJson (the dict plus the repair steps taken, empty when the text parsed clean), so a
repair is never invisible. Failure raises LLMKitJsonError(LLMKitError) carrying .rungs (what was tried) and
.diagnosis (why it failed). Dict only: a top-level array is an error. The granular functions stay public in
llmkit.json_repair for consumers that own their policy.
"""
from __future__ import annotations

import dataclasses

import pytest

import llmkit
from llmkit import LLMKitError, LLMKitJsonError, parse_json
from llmkit.json_parse import ParsedJson


def test_clean_text_has_no_steps():
    r = parse_json('{"a": 1}')
    assert isinstance(r, ParsedJson)
    assert r.data == {"a": 1} and tuple(r.steps) == ()


def test_result_is_frozen():
    r = parse_json('{"a": 1}')
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.data = {}  # type: ignore[misc]


def test_fence_is_stripped_and_recorded():
    r = parse_json('```json\n{"a": 1}\n```')
    assert r.data == {"a": 1} and tuple(r.steps) == ("strip_fence",)


def test_trailing_template_junk_is_tolerated_without_a_step():
    r = parse_json('{"a": 1}<|im_end|>')
    assert r.data == {"a": 1} and tuple(r.steps) == ()


def test_leading_prose_is_salvaged_and_recorded():
    r = parse_json('Here you go: {"a": 1}')
    assert r.data == {"a": 1} and tuple(r.steps) == ("salvage_object",)


def test_broken_brackets_are_repaired_and_the_rung_is_named():
    r = parse_json('{"a": [1, 2')
    assert r.data == {"a": [1, 2]} and "close_brackets" in r.steps


def test_fence_plus_repair_records_both_in_order():
    r = parse_json('```json\n{"a": [1, 2\n```')
    assert r.steps[0] == "strip_fence" and r.steps[-1] == "close_brackets"


def test_prose_plus_broken_text_is_repaired_from_the_first_brace():
    r = parse_json('Sure! {"a": [1, 2')
    assert r.data == {"a": [1, 2]} and r.steps[0] == "salvage_object" and "close_brackets" in r.steps


def test_hopeless_text_raises_the_typed_error_with_rungs_and_diagnosis():
    with pytest.raises(LLMKitJsonError) as e:
        parse_json("no json here at all")
    assert isinstance(e.value, LLMKitError)
    # The failure rungs are the ACTUAL attempted steps (the same
    # names the success path records): the honest diagnostic face.
    assert tuple(e.value.rungs) == ("decode", "salvage_object", "repair")
    assert isinstance(e.value.diagnosis, str) and e.value.diagnosis.strip()


def test_a_top_level_array_is_an_error_and_says_so():
    with pytest.raises(LLMKitJsonError) as e:
        parse_json("[1, 2, 3]")
    assert "object" in e.value.diagnosis


def test_empty_text_is_an_error():
    with pytest.raises(LLMKitJsonError):
        parse_json("   ")


def test_non_string_input_is_typed():
    with pytest.raises(llmkit.LLMKitRequestError):
        parse_json(None)  # type: ignore[arg-type]


def test_root_exports():
    assert "parse_json" in llmkit.__all__ and "LLMKitJsonError" in llmkit.__all__
    from llmkit.json_parse import parse_json as direct
    assert llmkit.parse_json is direct


def test_the_granular_ladder_stays_public_in_json_repair():
    from llmkit import json_repair
    for name in ("strip_fence", "decode_first_object", "salvage_object", "repair_json", "diagnose_json"):
        assert callable(getattr(json_repair, name))
