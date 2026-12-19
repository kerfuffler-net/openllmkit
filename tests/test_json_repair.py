"""llmkit.json_repair -- the JSON salvage ladder (ported from a downstream consumer).

THE LAW: EXTRACT or DETERMINISTICALLY COMPLETE, never guess. Every repair is content-preserving, rungs
compose, every fired rung is named in the receipt, ambiguity refuses (None). Fixtures are CRAFTED
analogues of the failure classes (never real record bytes).
"""
from __future__ import annotations

import json

import pytest

from llmkit.json_repair import (
    decode_first_object,
    diagnose_json,
    repair_json,
    salvage_object,
    strip_fence,
)

MISSING_BRACE = '{"tool_call": {"verb": "run", "arguments": {"command": "ls -la | head -5"}}'
CONTROL_CHARS = '{"summary": "first line\n\nsecond line\twith a tab"}'
MISSING_PROP_QUOTE = '{"answer": {"summary": "holds",evidence": "receipts", "next_steps": []}}'
INNER_QUOTE = '{"tool_call": {"verb": "run", "arguments": {"command": "echo \'the "real" path\' && ls"}}}'
TRUNCATED = '{"tool_call": {"verb": "edit", "arguments": {"new_text": "a row that never '


# ------------------------------------------------------------------ strip_fence

def test_strip_fence_plain_and_fenced():
    obj = '{"a": 1}'
    assert strip_fence(obj) == obj
    assert strip_fence(f"```json\n{obj}\n```") == obj
    assert strip_fence(f"```\n{obj}\n```") == obj
    assert strip_fence(f"   ```json\n{obj}\n   ```") == obj


def test_strip_fence_non_fence_untouched():
    noisy = "text with ``` inside and no newlines"
    assert strip_fence(noisy) == noisy
    assert strip_fence("```") == "```"


# ------------------------------------------------------------ decode_first_object

def test_decode_first_object_tolerates_trailing_tokens():
    obj = '{"answer": {"summary": "s"}}'
    assert decode_first_object(obj + "<|end|>junk") == json.loads(obj)


def test_decode_first_object_refuses_array_and_empty():
    with pytest.raises(ValueError):
        decode_first_object("[1, 2, 3]")
    with pytest.raises(json.JSONDecodeError):
        decode_first_object("")


# --------------------------------------------------------------- salvage_object

def test_salvage_leading_prose_reports_prefix():
    obj = {"answer": {"summary": "s"}}
    r = salvage_object("Here's my answer: " + json.dumps(obj))
    assert r is not None and r[0] == obj and r[1].startswith("Here's my answer")


def test_salvage_prefix_is_bounded_to_80():
    r = salvage_object("x" * 200 + '{"a": 1}')
    assert r is not None and len(r[1]) == 80


def test_salvage_refuses_broken_none_and_clean_pos_zero():
    assert salvage_object("prose {broken json here") is None
    assert salvage_object("just prose, no object") is None
    assert salvage_object('{"a": 1}') is None          # pos 0 is the clean path, not salvage


# ------------------------------------------------------------------- repair rungs

def test_rung_close_brackets():
    obj, rungs = repair_json(MISSING_BRACE)
    assert obj["tool_call"]["verb"] == "run" and rungs == ["close_brackets"]


def test_rung_control_chars():
    obj, rungs = repair_json(CONTROL_CHARS)
    assert "\n\n" in obj["summary"] and "\t" in obj["summary"] and rungs == ["control_chars"]


def test_rung_prop_quote():
    obj, rungs = repair_json(MISSING_PROP_QUOTE)
    assert obj["answer"]["evidence"] == "receipts" and "prop_quote" in rungs


def test_rung_inner_quote():
    obj, rungs = repair_json(INNER_QUOTE)
    assert '"real"' in obj["tool_call"]["arguments"]["command"] and "inner_quote" in rungs


def test_rungs_compose_in_order_and_are_all_named():
    obj, rungs = repair_json(CONTROL_CHARS[:-1])
    assert obj["summary"].startswith("first line")
    assert rungs == ["control_chars", "close_brackets"]


def test_valid_json_passes_clean_with_no_rungs():
    obj, rungs = repair_json('{"summary": "x", "blockers": ""}')
    assert obj["summary"] == "x" and rungs == []


def test_ambiguity_refuses_never_guesses():
    assert repair_json(TRUNCATED) is None
    assert repair_json("not json at all") is None
    assert repair_json("[1, 2]") is None                # dict-only door


def test_prop_quote_inserts_at_identifier_start_not_after_separator():
    from llmkit.json_repair import _fix_prop_quote
    obj = json.loads(_fix_prop_quote('{"a": {"b": 1}, evidence": 2}'))
    assert "evidence" in obj and " evidence" not in obj
    assert json.loads(_fix_prop_quote('{"a": 1,evidence": 2}')) == {"a": 1, "evidence": 2}


def test_content_is_never_altered_outside_the_fired_rung():
    obj, _ = repair_json('{"k": "v with, comma and } brace and : colon"')
    assert obj["k"] == "v with, comma and } brace and : colon"


# ----------------------------------------------------------------- diagnose_json

def _err(text):
    try:
        json.loads(text)
    except ValueError as e:
        return e
    raise AssertionError("expected a parse error")


def test_diagnose_names_the_class():
    assert "CUT OFF" in diagnose_json(TRUNCATED, _err(TRUNCATED))
    assert "escaped" in diagnose_json(CONTROL_CHARS, _err(CONTROL_CHARS))
    assert "missing its opening double quote" in diagnose_json('{"a": 1, b": 2}', _err('{"a": 1, b": 2}'))
    assert "missing closing bracket" in diagnose_json(MISSING_BRACE, _err(MISSING_BRACE))


def test_diagnose_without_position_does_not_crash():
    assert "no position" in diagnose_json("x", Exception("boom"))


# ------------------------------------------------------------ module discipline

def test_module_is_zero_dependency():
    import llmkit.json_repair as m
    src = open(m.__file__, encoding="utf-8").read()
    imports = [ln.strip() for ln in src.splitlines() if ln.startswith(("import ", "from "))]
    # stdlib only: json, re, and typing (annotations; no runtime dependency, no llmkit/third-party import)
    allowed = ("import json", "import re", "from __future__", "from typing import Any")
    assert all(i.startswith(allowed) for i in imports), imports


def test_granular_ladder_lives_in_the_module_not_at_root():
    import llmkit
    import llmkit.json_repair as m
    for name in ("repair_json", "diagnose_json", "salvage_object", "strip_fence", "decode_first_object"):
        assert callable(getattr(m, name))
        assert name in m.__all__ and name not in llmkit.__all__
