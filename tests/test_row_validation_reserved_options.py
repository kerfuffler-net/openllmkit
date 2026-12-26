"""behavior pins for the row-validation and reserved-options faces.

A bundled or consumer model row with default_max_tokens of 0 or a negative number parsed fine and would later be
sent to the provider as the output cap. It is refused at load, like context_window and max_output_tokens.
Anthropic's options reserved model/messages/stream/system but not tools/tool_choice, so options['tools'] bypassed
Tool validation and the tool_choice translation. Both are first-class arguments; options may not carry them.
"""
from __future__ import annotations

import copy
import json

import pytest

from llmkit import LLMKitRequestError, Message, Role
from llmkit.model_read import _parse_file
from llmkit.providers.anthropic.convert import _build_chat_payload

M = [Message(Role.USER, "hi")]


@pytest.mark.parametrize("bad", [0, -5])
def test_non_positive_default_max_tokens_is_refused(bad):
    raw = json.load(open("src/llmkit/data/openai_models.json", encoding="utf-8"))
    r = copy.deepcopy(raw)
    r["models"]["gpt-4o"]["default_max_tokens"] = bad
    with pytest.raises(ValueError, match="default_max_tokens"):
        _parse_file(r, "openai")


def test_a_positive_default_max_tokens_still_loads():
    raw = json.load(open("src/llmkit/data/openai_models.json", encoding="utf-8"))
    r = copy.deepcopy(raw)
    r["models"]["gpt-4o"]["default_max_tokens"] = 4096
    _parse_file(r, "openai")


@pytest.mark.parametrize("key,val", [("tools", [{"name": "x"}]), ("tool_choice", {"type": "any"})])
def test_anthropic_options_may_not_carry_first_class_tool_fields(key, val):
    # per-call input validation.
    with pytest.raises(LLMKitRequestError, match=key):
        _build_chat_payload("claude-sonnet-4-5", M, options={key: val})


def test_parse_file_returns_a_named_contract():
    # _parse_file's return is a NamedTuple: the seven loader inputs
    # carry names, not positional memory.
    raw = copy.deepcopy(json.load(
        open("src/llmkit/data/openai_models.json", encoding="utf-8")))
    res = _parse_file(raw, "openai")
    assert res.parsed == res[0] and res.fallthrough == res[4]
    assert res.minimum_cap == res[5]
    assert res.error_taxonomy[0] == res[3][0]