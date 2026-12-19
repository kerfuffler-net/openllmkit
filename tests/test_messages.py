"""Tests for the ``Message`` dataclass and content-block validation."""

from __future__ import annotations

import pytest

from llmkit import ImageBlock, Message, Role, TextBlock, ToolResultBlock, ToolUseBlock


class TestMessageConstruction:
    def test_string_content(self):
        m = Message(Role.USER, "hi")
        assert m.role == Role.USER
        assert m.content == "hi"

    def test_role_from_string(self):
        m = Message("user", "hi")
        assert m.role == Role.USER

    def test_unknown_role_stored_then_boundary_raises(self):
        # Construction is pure normalization; an
        # unknown role is stored raw and validate_messages() raises
        # with the closest-match hint at the API boundary.
        from llmkit.errors import LLMKitRequestError
        from llmkit.messages import validate_messages

        m = Message("robot", "hi")
        assert m.role == "robot"  # stored raw
        with pytest.raises(LLMKitRequestError, match="unknown role"):
            validate_messages([m])

    def test_list_content(self):
        m = Message(
            Role.USER,
            [TextBlock("describe"), ImageBlock(data=b"x", media_type="image/png")],
        )
        assert isinstance(m.content, list)
        assert len(m.content) == 2

    def test_list_with_bad_block_boundary_raises(self):
        from llmkit.errors import LLMKitRequestError
        from llmkit.messages import validate_messages

        m = Message(Role.USER, [{"text": "nope"}])
        with pytest.raises(LLMKitRequestError, match=r"content\[0\]"):
            validate_messages([m])

    def test_str_content_with_int_boundary_raises(self):
        from llmkit.errors import LLMKitRequestError
        from llmkit.messages import validate_messages

        m = Message(Role.USER, 42)
        with pytest.raises(LLMKitRequestError, match="str or list"):
            validate_messages([m])


class TestContentBlocks:
    def test_textblock(self):
        b = TextBlock("hello")
        assert b.text == "hello"

    def test_imageblock_defaults(self):
        b = ImageBlock(data=b"\x89PNG")
        assert b.media_type == "image/png"

    def test_imageblock_custom_media_type(self):
        b = ImageBlock(data=b"JPEG", media_type="image/jpeg")
        assert b.media_type == "image/jpeg"


class TestToolMessageCoercion:
    """Role.TOOL with a bare str is REJECTED: pass an explicit
    list[ToolResultBlock] with a real tool_call_id instead."""

    def test_tool_with_str_boundary_rejected(self):
        from llmkit.errors import LLMKitRequestError
        from llmkit.messages import validate_messages

        m = Message(Role.TOOL, "some result")
        with pytest.raises(LLMKitRequestError, match="ToolResultBlock"):
            validate_messages([m])

    def test_user_with_str_not_coerced(self):
        # Only Role.TOOL gets the str-to-ToolResultBlock treatment.
        m = Message(Role.USER, "hello")
        assert m.content == "hello"

    def test_tool_with_explicit_block_unchanged(self):
        block = ToolResultBlock(tool_call_id="call_1", content="ok")
        m = Message(Role.TOOL, [block])
        assert m.content == [block]

    def test_tool_with_list_of_wrong_block_boundary_raises(self):
        from llmkit.errors import LLMKitRequestError
        from llmkit.messages import validate_messages

        m = Message(Role.TOOL, [TextBlock("nope")])
        with pytest.raises(LLMKitRequestError, match="Role.TOOL"):
            validate_messages([m])

    def test_tool_with_int_boundary_raises(self):
        # Int is not str or list, so the str branch does not apply;
        # the content-type path fires at the boundary.
        from llmkit.errors import LLMKitRequestError
        from llmkit.messages import validate_messages

        m = Message(Role.TOOL, 42)
        with pytest.raises(LLMKitRequestError, match="str or list"):
            validate_messages([m])


class TestValidateMessagesBoundary:
    """Validation moved from Message.__post_init__
    to the API boundary. Construction NEVER raises; client methods
    that take ``messages`` reject invalid lists with
    LLMKitRequestError before provider resolution."""

    def test_construction_never_raises_on_garbage(self):
        # The whole point of the move: building a bad Message is a
        # data problem, not an exception. Stored as given.
        Message("robot", "hi")
        Message(Role.TOOL, "loose string")
        Message(Role.USER, 42)
        Message(Role.USER, [object()])

    def test_valid_messages_pass(self):
        from llmkit.messages import validate_messages

        # The boundary now enforces the
        # tool-call graph -- the valid fixture carries a well-formed
        # call/result pair (an unmatched result is refuse-lobby class).
        validate_messages([
            Message(Role.SYSTEM, "sys"),
            Message(Role.USER, "hi"),
            Message(Role.ASSISTANT, [ToolUseBlock(id="c1", name="f", input={})]),
            Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="ok")]),
        ])

    def test_none_rejected(self):
        from llmkit.errors import LLMKitRequestError
        from llmkit.messages import validate_messages

        with pytest.raises(LLMKitRequestError, match="got None"):
            validate_messages(None)

    def test_non_message_entry_rejected_with_index(self):
        from llmkit.errors import LLMKitRequestError
        from llmkit.messages import validate_messages

        with pytest.raises(LLMKitRequestError, match=r"messages\[1\]"):
            validate_messages([Message(Role.USER, "ok"), "not a message"])

    def test_unknown_role_hint_names_closest(self):
        from llmkit.errors import LLMKitRequestError
        from llmkit.messages import validate_messages

        with pytest.raises(LLMKitRequestError, match="did you mean 'user'"):
            validate_messages([Message("usre", "hi")])

    def test_empty_list_rejected_for_non_tool_roles(self):
        # An empty content list on any non-tool role must
        # fail at the boundary, not late at the provider (OpenAI would
        # serialize it to content:null -> 400).
        from llmkit.errors import LLMKitRequestError
        from llmkit.messages import validate_messages

        for role in (Role.SYSTEM, Role.USER, Role.ASSISTANT):
            with pytest.raises(
                LLMKitRequestError, match="empty content list"
            ):
                validate_messages([Message(role, [])])

    def test_empty_list_tool_role_keeps_tool_specific_message(self):
        # The pre-existing Role.TOOL message must be preserved verbatim.
        from llmkit.errors import LLMKitRequestError
        from llmkit.messages import validate_messages

        with pytest.raises(
            LLMKitRequestError, match="at least one ToolResultBlock"
        ):
            validate_messages([Message(Role.TOOL, [])])

    def test_client_complete_rejects_invalid_eagerly(self):
        # The boundary is the client method, not just the helper.
        # Option B: validation lives in the orchestrator (aop_complete),
        # which runs AFTER provider resolution. So a resolvable model
        # is required to reach the validation step; the invalid message
        # list then raises before any network activity.
        from llmkit import LLMClient
        from llmkit.client_config import ClientConfig
        from llmkit.errors import LLMKitRequestError

        client = LLMClient(
            config=ClientConfig(
                default_provider=None, default_model=None,
                default_embed_model=None,
            ),
        )
        bad = [Message("robot", "hi")]
        with pytest.raises(LLMKitRequestError, match="unknown role"):
            client.complete(bad, model="mock/helmsman")

    def test_client_stream_rejects_invalid_eagerly(self):
        from llmkit import LLMClient
        from llmkit.client_config import ClientConfig
        from llmkit.errors import LLMKitRequestError

        client = LLMClient(
            config=ClientConfig(
                default_provider=None, default_model=None,
                default_embed_model=None,
            ),
        )
        with pytest.raises(LLMKitRequestError, match="ToolResultBlock"):
            list(client.complete_stream([Message(Role.TOOL, "loose")]))

    def test_client_acomplete_rejects_invalid_eagerly(self):
        import asyncio

        from llmkit import AsyncLLMClient
        from llmkit.client_config import ClientConfig
        from llmkit.errors import LLMKitRequestError

        # Option B: validation lives in the orchestrator (aop_complete),
        # which runs AFTER provider resolution. A resolvable model is
        # required to reach the validation step.
        client = AsyncLLMClient(
            config=ClientConfig(
                default_provider=None, default_model=None,
                default_embed_model=None,
            ),
        )
        with pytest.raises(LLMKitRequestError, match="unknown role"):
            asyncio.run(client.acomplete(
                [Message("robot", "hi")], model="mock/helmsman",
            ))

    def test_client_astream_rejects_invalid_eagerly(self):
        import asyncio

        from llmkit import AsyncLLMClient
        from llmkit.client_config import ClientConfig
        from llmkit.errors import LLMKitRequestError

        client = AsyncLLMClient(
            config=ClientConfig(
                default_provider=None, default_model=None,
                default_embed_model=None,
            ),
        )

        async def consume():
            async for _ in client.acomplete_stream([Message("robot", "hi")]):
                pass

        with pytest.raises(LLMKitRequestError, match="unknown role"):
            asyncio.run(consume())


# --- estimate_request validates at the boundary -----

def test_estimate_request_validates_messages_typed():
    """A malformed message list raises the typed
    LLMKitRequestError at the boundary, not a raw AttributeError from
    the serialization walk."""
    import pytest
    from llmkit.density import estimate_request
    from llmkit.errors import LLMKitRequestError
    with pytest.raises(LLMKitRequestError, match="expected Message"):
        estimate_request([Message(Role.USER, "ok"), "junk"])
    # Malformed tool graph (result with no call) is refused too: the
    # boundary validator's reach includes the estimator's front door.
    with pytest.raises(LLMKitRequestError, match="no preceding open ToolUseBlock"):
        estimate_request([
            Message(Role.TOOL, [ToolResultBlock(tool_call_id="ghost", content="r")]),
        ])


def test_tool_use_provider_data_must_be_dict_or_none():
    # Optional tool-block field types get boundary-checked too.
    from llmkit.errors import LLMKitRequestError
    from llmkit.messages import ToolUseBlock, validate_messages
    with pytest.raises(LLMKitRequestError, match="provider_data"):
        validate_messages([
            Message(Role.ASSISTANT, [ToolUseBlock(id="c1", name="f", input={},
                                                  provider_data="junk")])])


def test_tool_result_is_error_must_be_bool():
    # The is_error check rides a VALID tool graph: association
    # validation runs before the field checks.
    from llmkit.errors import LLMKitRequestError
    from llmkit.messages import ToolResultBlock, ToolUseBlock, validate_messages
    with pytest.raises(LLMKitRequestError, match="is_error"):
        validate_messages([
            Message(Role.ASSISTANT, [ToolUseBlock(id="c1", name="f", input={})]),
            Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="r",
                                                is_error="true")]),
        ])
