"""New deterministic repair rungs: trailing_comma, comments, single_quotes, py_literals.

Each fixes exactly one thing with exactly one legal reading, is string-aware, and is named in the receipt.
Anything that would need a guess (truncated strings, missing commas, unquoted keys, an unescaped apostrophe)
still refuses.
"""
from __future__ import annotations

import pytest

from llmkit.errors import LLMKitJsonError
from llmkit.json_parse import parse_json
from llmkit.json_repair import repair_json


def _r(text):
    return repair_json(text)


# ------------------------------------------------------------- trailing_comma
def test_trailing_comma_in_an_object():
    assert _r('{"a": 1, "b": 2,}') == ({"a": 1, "b": 2}, ["trailing_comma"])


def test_trailing_comma_in_nested_arrays_and_objects():
    assert _r('{"a": [1, 2,], "b": {"c": 3,},}') == ({"a": [1, 2], "b": {"c": 3}}, ["trailing_comma"])


def test_trailing_comma_with_whitespace_before_the_closer():
    assert _r('{"a": 1,\n}') == ({"a": 1}, ["trailing_comma"])


def test_a_comma_brace_inside_a_string_is_content_not_a_trailing_comma():
    assert _r('{"a": "x,}", "b": 2,}') == ({"a": "x,}", "b": 2}, ["trailing_comma"])


def test_valid_json_with_comma_brace_in_a_string_fires_no_rung():
    assert _r('{"a": "x,}"}') == ({"a": "x,}"}, [])


def test_truncated_after_a_comma_closes_and_drops_the_comma():
    assert _r('{"a": 1,') == ({"a": 1}, ["close_brackets", "trailing_comma"])


def test_a_dangling_key_after_a_comma_still_refuses():
    assert _r('{"a": 1, "b":') is None


# ------------------------------------------------------------------- comments
def test_line_comment_is_removed():
    assert _r('{"a": 1, // note\n "b": 2}') == ({"a": 1, "b": 2}, ["comments"])


def test_block_comment_is_removed():
    assert _r('{"a": /* one */ 1, "b": 2}') == ({"a": 1, "b": 2}, ["comments"])


def test_comment_markers_inside_strings_survive():
    # A clean object with trailing comment junk parses through the
    # same trailing-junk tolerance the clean path grants (the
    # composition door's probe matches decode_first_object): no rung
    # fires; the string-embedded markers were never the ladder's to
    # touch.
    assert _r('{"u": "http://x/y", "v": "/* no */"} // tail') == ({"u": "http://x/y", "v": "/* no */"}, [])


def test_an_unterminated_block_comment_refuses():
    assert _r('{"a": 1 /* oops') is None


# ----------------------------------------------------------------- single_quotes
def test_single_quoted_keys_and_values():
    assert _r("{'a': 'x', 'b': [1, 'y']}") == ({"a": "x", "b": [1, "y"]}, ["single_quotes"])


def test_a_double_quote_inside_a_single_quoted_string_is_escaped():
    assert _r("{'a': 'say \"hi\"'}") == ({"a": 'say "hi"'}, ["single_quotes"])


def test_an_escaped_apostrophe_is_unescaped():
    assert _r("{'a': 'it\\'s'}") == ({"a": "it's"}, ["single_quotes"])


def test_an_unescaped_apostrophe_refuses():
    assert _r("{'a': 'it's fine'}") is None


def test_an_apostrophe_inside_a_double_quoted_string_is_untouched():
    assert _r('{"a": "it\'s", "b": 1,}') == ({"a": "it's", "b": 1}, ["trailing_comma"])


def test_an_unterminated_single_quoted_string_refuses():
    assert _r("{'a': 'oops") is None


# ----------------------------------------------------------------- py_literals
def test_python_literals():
    assert _r('{"a": True, "b": None, "c": False}') == ({"a": True, "b": None, "c": False}, ["py_literals"])


def test_the_words_inside_strings_are_content():
    assert _r('{"a": "True", "b": None}') == ({"a": "True", "b": None}, ["py_literals"])


def test_a_longer_identifier_is_not_a_literal():
    assert _r('{"a": Nonesuch}') is None
    assert _r('{"a": TrueValue}') is None


def test_a_python_style_dict_uses_both_rungs_in_order():
    assert _r("{'a': True, 'b': None}") == ({"a": True, "b": None}, ["single_quotes", "py_literals"])


# ----------------------------------------------------- what still refuses (no guessing)
@pytest.mark.parametrize("text", [
    '{"a": "hello wor',          # truncated string
    '{"a": 1 "b": 2}',           # missing comma
    '{a: 1, b: 2}',              # unquoted keys
    '{"a": 1,, "b": 2}',         # double comma
    '{,"a": 1}',                 # leading comma
])
def test_ambiguous_input_still_refuses(text):
    assert _r(text) is None


# ------------------------------------------------------------------- the door
def test_parse_json_records_the_new_steps():
    r = parse_json('```json\n{"a": 1, // c\n}\n```')
    assert r.data == {"a": 1}
    assert r.steps == ("strip_fence", "comments", "trailing_comma")


def test_leading_prose_then_a_trailing_comma():
    r = parse_json('Here: {"a": 1,}')
    assert r.data == {"a": 1}
    assert r.steps == ("salvage_object", "trailing_comma")


def test_parse_json_still_raises_typed_on_a_truncated_string():
    with pytest.raises(LLMKitJsonError):
        parse_json('{"a": "hello wor')
