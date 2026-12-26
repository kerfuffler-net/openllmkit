"""ContentBlock (a Union) and the isinstance tuple in _validate_content must not be
two places to edit for a new block type: the tuple is derived from the Union, so they cannot drift."""
from __future__ import annotations

import typing

import llmkit.messages as m
from llmkit import Message, Role


def test_the_runtime_tuple_is_derived_from_the_union():
    assert m._CONTENT_BLOCK_TYPES == typing.get_args(m.ContentBlock)


def test_every_union_member_is_accepted_by_validation():
    ok = {
        m.TextBlock: m.TextBlock("hi"),
        m.ImageBlock: m.ImageBlock(data=b"x", media_type="image/png"),
    }
    for cls in (m.TextBlock, m.ImageBlock):
        Message(Role.USER, [ok[cls]])


def test_a_non_block_is_still_refused():
    import pytest
    from llmkit import LLMKitRequestError
    from llmkit.messages import validate_messages
    with pytest.raises(LLMKitRequestError, match="content"):
        validate_messages([Message(Role.USER, [object()])])
