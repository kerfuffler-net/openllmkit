"""Unit tests for ``GeminiProvider``.

We mock ``httpx.Client`` (via ``provider._transport._client``) to assert the
wire payload and the parsed ``ChatResponse`` / ``StreamChunk`` shape.
No real HTTP calls are made.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import json
from unittest.mock import MagicMock, AsyncMock

import httpx
import pytest

from llmkit import (
    ImageBlock,
    Message,
    ResponseSchema,
    Role,
    TextBlock,
    Tool,
    ToolChoice,
    ToolResultBlock,
    ToolUseBlock,
)
from llmkit.errors import (
    LLMKitRequestError,
    LLMKitAuthError,
    LLMKitConfigurationError,
    LLMKitProviderError,
    LLMKitRateLimitError,
)
from llmkit.providers.gemini import GeminiProvider


# -- helpers ---------------------------------------------------------------


def _mock_response(status: int = 200, json_payload: dict | None = None, text: str = ""):
    """Build a mock ``httpx.Response``-like object."""
    r = MagicMock()
    r.status_code = status
    r.text = text or json.dumps(json_payload or {})
    r.content = r.text.encode("utf-8")
    r.json.return_value = json_payload or {}
    return r


def _make_provider(**kwargs) -> GeminiProvider:
    """Create a GeminiProvider with a dummy API key."""
    kwargs.setdefault("api_key", "test-key")
    return GeminiProvider(**kwargs)


def _sse_lines(events: list[dict]) -> list[str]:
    """Build SSE wire lines from data dicts (Gemini uses unnamed events)."""
    lines: list[str] = []
    for data in events:
        lines.append(f"data: {json.dumps(data)}")
        lines.append("")  # blank line terminates the event
    return lines


def _stream_response(lines: list[str]) -> MagicMock:
    """Build a mock httpx response whose ``stream()`` returns a context
    manager that yields a response whose ``iter_lines()`` returns the
    given lines.
    """
    cm = MagicMock()
    cm.__enter__.return_value.iter_lines.return_value = iter(lines)
    cm.__enter__.return_value.status_code = 200
    cm.__enter__.return_value.read = MagicMock()
    return cm


def _async_stream_response(lines: list[str]) -> MagicMock:
    """Build a mock async httpx response for async streaming."""
    cm = MagicMock()
    cm.__aenter__.return_value.status_code = 200
    cm.__aenter__.return_value.aread = AsyncMock()
    # aiter_lines returns an async iterator
    async def _aiter():
        for line in lines:
            yield line
    # MagicMock can't handle async iteration directly; use a side_effect
    # that returns the async generator.
    cm.__aenter__.return_value.aiter_lines = MagicMock(side_effect=lambda: _aiter())
    return cm


# -- config ----------------------------------------------------------------


class TestGeminiConfig:
    """Per-subclass kwarg validation."""

    def test_unknown_kwarg_raises(self):
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            GeminiProvider(api_key="k", base_urll="https://x")  # typo

    def test_known_kwargs_accepted(self):
        # The custom host rides the allowlist law: the knob is the
        # confession face the law names.
        p = GeminiProvider(api_key="k", base_url="https://x", timeout=10.0,
                           allow_custom_base_url=True)
        assert p.base_url == "https://x"
        assert p.timeout == 10.0

    def test_missing_api_key_raises(self):
        import os
        old = os.environ.pop("GEMINI_API_KEY", None)
        try:
            with pytest.raises(LLMKitConfigurationError):
                GeminiProvider()
        finally:
            if old is not None:
                os.environ["GEMINI_API_KEY"] = old

    def test_default_base_url(self):
        p = _make_provider()
        assert p.base_url == "https://generativelanguage.googleapis.com"


# -- complete() ------------------------------------------------------------


class TestGeminiComplete:
    def test_basic_text_only(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "candidates": [{
                    "content": {"role": "model", "parts": [{"text": "hi"}]},
                    "finishReason": "STOP",
                }],
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 2,
                    "totalTokenCount": 7,
                },
                "modelVersion": "gemini-3.6-flash",
            },
        )
        resp = client.complete(
            CompletionRequest("gemini-3.6-flash",
            [Message(Role.USER, "hello")]),
        )
        assert resp.text == "hi"
        assert resp.provider == "gemini"
        assert resp.model == "gemini-3.6-flash"
        assert resp.finish_reason == "stop"
        assert resp.usage == {"input_tokens": 5, "output_tokens": 2, "cached_input_tokens": None, "cache_creation_input_tokens": None, "reasoning_tokens": None}

        # Verify wire shape.
        client._transport._client.post.assert_called_once()
        call = client._transport._client.post.call_args
        url = call.args[0]
        assert url.endswith("/v1beta/models/gemini-3.6-flash:generateContent")
        payload = call.kwargs["json"]
        assert "contents" in payload
        assert payload["contents"] == [
            {"role": "user", "parts": [{"text": "hello"}]},
        ]
        assert "systemInstruction" not in payload

    def test_url_quote_keeps_path_shape(self):
        # A model id can never reshape the request path: the
        # percentage-escape keeps reserved chars (":", "/", "?")
        # inside the single path segment.
        from llmkit.providers.gemini.provider import _quote
        assert _quote("a/b:c?d") == "a%2Fb%3Ac%3Fd"

    def test_system_prompt(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "candidates": [{
                    "content": {"role": "model", "parts": [{"text": "ok"}]},
                    "finishReason": "STOP",
                }],
            },
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash",
            [Message(Role.SYSTEM, "be brief"), Message(Role.USER, "hello")]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["systemInstruction"] == {"parts": [{"text": "be brief"}]}
        # System should NOT appear in contents.
        for c in payload["contents"]:
            assert c["role"] != "system"

    def test_assistant_role_maps_to_model(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]},
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash",
            [
                Message(Role.USER, "hello"),
                Message(Role.ASSISTANT, "hi there"),
                Message(Role.USER, "bye"),
            ]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        roles = [c["role"] for c in payload["contents"]]
        assert roles == ["user", "model", "user"]

    def test_options_to_generation_config(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash",
            [Message(Role.USER, "hi")],
            options={"temperature": 0.7, "max_tokens": 100, "top_p": 0.9, "top_k": 40}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        gc = payload["generationConfig"]
        assert gc["temperature"] == 0.7
        assert gc["maxOutputTokens"] == 100
        assert gc["topP"] == 0.9
        assert gc["topK"] == 40

    def test_stop_sequences(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash",
            [Message(Role.USER, "hi")],
            options={"stop": ["END", "STOP"]}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["generationConfig"]["stopSequences"] == ["END", "STOP"]

    def test_format_schema_json_mode(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": '{"x": 1}'}]}, "finishReason": "STOP"}]}
        )
        schema = {"type": "object", "properties": {"x": {"type": "number"}}}
        client.complete(
            CompletionRequest("gemini-3.6-flash",
            [Message(Role.USER, "give me json")],
            format_schema=schema),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        gc = payload["generationConfig"]
        assert gc["responseMimeType"] == "application/json"
        # responseJsonSchema (responseSchema rejects additionalProperties live)
        assert gc["responseJsonSchema"] == schema

    def test_format_schema_with_response_schema_object(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": '{"x": 1}'}]}, "finishReason": "STOP"}]}
        )
        rs = ResponseSchema(name="answer", schema={"type": "object", "properties": {"x": {"type": "number"}}})
        client.complete(
            CompletionRequest("gemini-3.6-flash",
            [Message(Role.USER, "give me json")],
            format_schema=rs),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        gc = payload["generationConfig"]
        assert gc["responseMimeType"] == "application/json"
        assert "responseJsonSchema" in gc and "responseSchema" not in gc

    def test_empty_messages_raises(self):
        client = _make_provider()
        with pytest.raises(LLMKitRequestError, match="at least one"):
            client.complete(CompletionRequest("gemini-3.6-flash", []))

    def test_only_system_message_raises(self):
        client = _make_provider()
        # A typed error (library hierarchy), not a bare ValueError;
        # per-call input validation raises LLMKitRequestError.
        with pytest.raises(LLMKitRequestError, match="at least one non-system"):
            client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.SYSTEM, "sys")]))


# -- tools -----------------------------------------------------------------


class TestGeminiTools:
    def test_tool_passed_in_payload(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": ""}]}, "finishReason": "STOP"}]}
        )
        tools = [Tool(name="get_weather", description="Get weather",
                      parameters={"type": "object", "properties": {"city": {"type": "string"}}})]
        client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "weather?")], tools=tools))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert "tools" in payload
        assert payload["tools"][0]["functionDeclarations"][0]["name"] == "get_weather"
        assert payload["tools"][0]["functionDeclarations"][0]["parameters"] == {
            "type": "object", "properties": {"city": {"type": "string"}}
        }

    def test_tool_call_parsed_in_response(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{
                            "functionCall": {
                                "id": "call_1",
                                "name": "get_weather",
                                "args": {"city": "Paris"},
                            }
                        }],
                    },
                    "finishReason": "STOP",
                }],
            },
        )
        resp = client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "weather?")],
            tools=[Tool(name="get_weather", description="x", parameters={})]),
        )
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].id == "call_1"
        assert resp.tool_calls[0].name == "get_weather"
        assert resp.tool_calls[0].arguments == {"city": "Paris"}
        assert resp.finish_reason == "tool_calls"  # a tool turn

    def test_tool_choice_auto(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice=ToolChoice.auto()),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["toolConfig"] == {"functionCallingConfig": {"mode": "AUTO"}}

    def test_tool_choice_none(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice=ToolChoice.none()),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["toolConfig"] == {"functionCallingConfig": {"mode": "NONE"}}

    def test_tool_choice_required(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice=ToolChoice.required()),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["toolConfig"] == {"functionCallingConfig": {"mode": "ANY"}}

    def test_tool_choice_specific_tool(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")],
            tools=[Tool(name="get_weather", description="x", parameters={})],
            tool_choice=ToolChoice.tool("get_weather")),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"
        assert payload["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"] == ["get_weather"]

    def test_tool_choice_string(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice="auto"),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["toolConfig"] == {"functionCallingConfig": {"mode": "AUTO"}}


# -- message translation ---------------------------------------------------


class TestGeminiMessageTranslation:
    def test_text_blocks(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash",
            [Message(Role.USER, [TextBlock("hello"), TextBlock("world")])]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        parts = payload["contents"][0]["parts"]
        assert parts == [{"text": "hello"}, {"text": "world"}]

    def test_image_block(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        import base64
        png_bytes = b"\x89PNG_FAKE"
        client.complete(
            CompletionRequest("gemini-3.6-flash",
            [
                Message(Role.USER, [
                    TextBlock("What is this?"),
                    ImageBlock(data=png_bytes, media_type="image/png"),
                ]),
            ]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        parts = payload["contents"][0]["parts"]
        assert parts[0] == {"text": "What is this?"}
        assert "inlineData" in parts[1]
        assert parts[1]["inlineData"]["mimeType"] == "image/png"
        assert parts[1]["inlineData"]["data"] == base64.b64encode(png_bytes).decode("ascii")

    def test_tool_use_block_in_assistant(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash",
            [
                Message(Role.USER, "weather?"),
                Message(Role.ASSISTANT, [
                    ToolUseBlock(id="call_1", name="get_weather", input={"city": "Paris"}),
                ]),
                Message(Role.USER, "thanks"),
                Message(Role.TOOL, [
                    ToolResultBlock(tool_call_id="call_1", content='{"temp": 18}'),
                ]),
            ]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assistant_parts = payload["contents"][1]["parts"]
        assert assistant_parts[0]["functionCall"]["id"] == "call_1"
        assert assistant_parts[0]["functionCall"]["name"] == "get_weather"
        assert assistant_parts[0]["functionCall"]["args"] == {"city": "Paris"}

    def test_tool_result_block(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash",
            [
                Message(Role.USER, "weather?"),
                Message(Role.ASSISTANT, [
                    ToolUseBlock(id="call_1", name="get_weather", input={"city": "Paris"}),
                ]),
                Message(Role.TOOL, [
                    ToolResultBlock(tool_call_id="call_1", content='{"temp": 18}'),
                ]),
            ]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        tool_result_turn = payload["contents"][2]
        # Role.TOOL must map to Gemini's "user" role, not
        # the literal "tool" string (Gemini only accepts "user"/"model").
        assert tool_result_turn["role"] == "user"
        tool_result_parts = tool_result_turn["parts"]
        assert tool_result_parts[0]["functionResponse"]["id"] == "call_1"
        assert tool_result_parts[0]["functionResponse"]["name"] == "get_weather"
        assert tool_result_parts[0]["functionResponse"]["response"]["result"] == '{"temp": 18}'

    def test_tool_result_block_unknown_id_raises(self):
        """ToolResultBlock with unknown tool_call_id must raise, not silently use 'unknown'.

        Raises a typed LLMKitError naming the missing id.
        """
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        with pytest.raises(LLMKitRequestError, match="no preceding open ToolUseBlock"):
            client.complete(
                CompletionRequest("gemini-3.6-flash",
                [
                    Message(Role.USER, "weather?"),
                    Message(Role.ASSISTANT, [
                        ToolUseBlock(id="call_1", name="get_weather", input={"city": "Paris"}),
                    ]),
                    Message(Role.TOOL, [
                        ToolResultBlock(tool_call_id="call_999", content="oops"),
                    ]),
                ]),
            )

    def test_duplicate_tool_id_raises(self):
        """A duplicate tool_call_id in messages must raise, not silently
        let the later ToolUseBlock overwrite the earlier in the
        tool_name_map (which would resolve a subsequent
        ToolResultBlock to the wrong tool name).
        """
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        with pytest.raises(LLMKitRequestError, match="duplicate tool call id 'call_1'"):
            client.complete(
                CompletionRequest("gemini-3.6-flash",
                [
                    Message(Role.USER, "weather?"),
                    Message(Role.ASSISTANT, [
                        ToolUseBlock(id="call_1", name="get_weather", input={"city": "Paris"}),
                        ToolUseBlock(id="call_1", name="get_time", input={"tz": "UTC"}),
                    ]),
                ]),
            )

    def test_cross_turn_id_reuse_is_legal(self):
        """The boundary law is per-turn: within-turn duplicate ids
        fail loud; cross-turn reuse is legal (one use per turn). The
        build accepts it and the request ships.
        """
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash",
            [
                Message(Role.USER, "weather?"),
                Message(Role.ASSISTANT, [
                    ToolUseBlock(id="call_1", name="get_weather", input={"city": "Paris"}),
                ]),
                Message(Role.TOOL, [
                    ToolResultBlock(tool_call_id="call_1", content='{"temp": 18}'),
                ]),
                Message(Role.ASSISTANT, [
                    ToolUseBlock(id="call_1", name="get_weather", input={"city": "Lyon"}),
                ]),
                Message(Role.TOOL, [
                    ToolResultBlock(tool_call_id="call_1", content='{"temp": 21}'),
                ]),
            ]),
        )

    def test_converter_duplicate_id_raises_per_turn(self):
        """Direct-converter face: _messages_to_gemini's own duplicate
        id raise fires per turn (the client path pre-empts it at the
        canonical validator, so this pins the defense-in-depth face).
        """
        from llmkit.providers.gemini.convert import _messages_to_gemini

        messages = [
            Message(Role.USER, "weather?"),
            Message(Role.ASSISTANT, [
                ToolUseBlock(id="call_1", name="get_weather", input={"city": "Paris"}),
                ToolUseBlock(id="call_1", name="get_time", input={"tz": "UTC"}),
            ]),
        ]
        with pytest.raises(LLMKitRequestError, match="Duplicate tool_call_id 'call_1'"):
            _messages_to_gemini(messages)

    def test_capability_ladder_idempotent(self):
        """translate_gemini_entry reads capability inference from the
        bundled gemini_models.json via the base-class ladder (spec 050).
        Calling it twice for the same model id must return identical
        capability results; the ladder reads the data file.
        """
        from llmkit.providers.gemini.models import translate_gemini_entry

        from llmkit.model_resolve import compose

        e1 = compose("gemini", "gemini-3.6-flash", translate_gemini_entry({"name": "gemini-3.6-flash"}))
        e2 = compose("gemini", "gemini-3.6-flash", translate_gemini_entry({"name": "gemini-3.6-flash"}))
        # Both calls see the identical capability inference.
        assert e1.capabilities["tool_use"] == e2.capabilities["tool_use"]
        assert e1.capabilities["thinking"] == e2.capabilities["thinking"]
        # The exact models entry for gemini-3.6-flash is authoritative.
        assert e1.capabilities["tool_use"] is True
        assert e1.capabilities["thinking"] is True

    def test_multiple_system_messages_concatenated(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash",
            [
                Message(Role.SYSTEM, "rule 1"),
                Message(Role.SYSTEM, "rule 2"),
                Message(Role.USER, "hi"),
            ]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        si = payload["systemInstruction"]
        assert "rule 1" in si["parts"][0]["text"]
        assert "rule 2" in si["parts"][0]["text"]


# -- finish reason mapping -------------------------------------------------


class TestGeminiFinishReasonMapping:
    @pytest.mark.parametrize("gemini_reason,expected", [
        ("STOP", "stop"),
        ("MAX_TOKENS", "length"),
        ("OTHER", "stop"),
        ("MALFORMED_FUNCTION_CALL", "tool_calls"),
    ])
    def test_finish_reason_mapping(self, gemini_reason, expected):
        """Normal finish reasons are returned in the response."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "candidates": [{
                    "content": {"parts": [{"text": "x"}]},
                    "finishReason": gemini_reason,
                }],
            },
        )
        resp = client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]))
        assert resp.finish_reason == expected

    @pytest.mark.parametrize("gemini_reason", [
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        # The blocked set is ONE home with the finish-reason
        # table (derived in gemini/parse.py): the three table-only
        # content_filter reasons (LANGUAGE, IMAGE_SAFETY, SPII) are
        # blocks; safety-block finish reasons raise unchanged.
        "LANGUAGE",
        "IMAGE_SAFETY",
        "SPII",
    ])
    def test_safety_finish_reason_raises(self, gemini_reason):
        """Safety-block finish reasons raise LLMKitProviderError."""
        from llmkit.errors import LLMKitProviderError
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "candidates": [{
                    "content": {"parts": [{"text": "x"}]},
                    "finishReason": gemini_reason,
                }],
            },
        )
        with pytest.raises(LLMKitProviderError, match="response blocked"):
            client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]))

    def test_unknown_finish_reason_is_refused_loud(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "candidates": [{
                    "content": {"parts": [{"text": "x"}]},
                    "finishReason": "NEW_REASON",
                }],
            },
        )
        with pytest.raises(LLMKitProviderError, match="unknown gemini finish reason"):
            client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]))

    def test_none_finish_reason(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "candidates": [{
                    "content": {"parts": [{"text": "x"}]},
                }],
            },
        )
        resp = client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]))
        assert resp.finish_reason is None


# -- error handling --------------------------------------------------------


class TestGeminiErrors:
    def test_auth_error_401(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(401, text="unauthorized")
        with pytest.raises(LLMKitAuthError):
            client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]))

    def test_rate_limit_error_429(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(429, text="slow down")
        with pytest.raises(LLMKitRateLimitError):
            client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]))

    def test_provider_error_500(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(500, text="boom")
        with pytest.raises(LLMKitProviderError) as ei:
            client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]))
        assert ei.value.status == 500

    def test_401_auth_error_message_is_extracted_field_not_raw_body(self):
        # The exception message is the extracted error-message field,
        # never the raw response body: the JSON carries non-message
        # noise fields (echoed HTML), and a raw-body dump would leak
        # them into the message and fail the asserts below.
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            401,
            json_payload={
                "error": {"code": 401, "message": "api key invalid", "status": "UNAUTHENTICATED"},
                "debug_html": "RAWBODY-NOISE-<html>echoed prompt billing</html>-RAWBODY-NOISE",
            },
        )
        with pytest.raises(LLMKitAuthError) as ei:
            client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]))
        assert ei.value.message == "api key invalid"
        assert "RAWBODY-NOISE" not in ei.value.message
        assert "echoed prompt" not in ei.value.message


# -- streaming -------------------------------------------------------------


class TestGeminiStream:
    def test_basic_streaming(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.stream.return_value = _stream_response(_sse_lines([
            {"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": " world"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": ""}]}, "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2}},
        ]))
        chunks = list(client.complete_stream(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")])))
        # Two text chunks + one final chunk with finish_reason and usage.
        assert chunks[0].text == "Hello"
        assert chunks[1].text == " world"
        assert chunks[-1].finish_reason == "stop"
        assert chunks[-1].usage == {"input_tokens": 3, "output_tokens": 2, "cached_input_tokens": None, "cache_creation_input_tokens": None, "reasoning_tokens": None}

    def test_stream_with_tools(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.stream.return_value = _stream_response(_sse_lines([
            {"candidates": [{"content": {"parts": [{"text": "Let me check."}]}}]},
            {"candidates": [{
                "content": {
                    "parts": [{
                        "functionCall": {
                            "id": "call_1",
                            "name": "get_weather",
                            "args": {"city": "Paris"},
                        }
                    }]
                },
                "finishReason": "STOP",
            }]},
        ]))
        chunks = list(client.complete_stream(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "weather?")],
            tools=[Tool(name="get_weather", description="x", parameters={})]),
        ))
        # Text chunk
        assert chunks[0].text == "Let me check."
        # Final chunk carries the tool call
        final = chunks[-1]
        assert final.finish_reason == "tool_calls"  # a tool turn
        assert len(final.tool_calls) == 1
        assert final.tool_calls[0].id == "call_1"
        assert final.tool_calls[0].name == "get_weather"
        assert final.tool_calls[0].arguments == {"city": "Paris"}

    def test_stream_safety_finish_reason_raises(self):
        """A safety/recitation/blocklist/prohibited finish reason
        mid-stream must raise LLMKitProviderError (mirroring non-streaming
        _parse_response), not yield a clean terminal chunk."""
        from llmkit.errors import LLMKitProviderError
        for reason in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"):
            client = _make_provider()
            client._transport._client = MagicMock()
            client._transport._client.stream.return_value = _stream_response(_sse_lines([
                {"candidates": [{"content": {"parts": [{"text": "partial"}]}}]},
                {"candidates": [{"content": {"parts": []}, "finishReason": reason}]},
            ]))
            with pytest.raises(LLMKitProviderError, match="response blocked"):
                list(client.complete_stream(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")])))

    def test_stream_truncated(self):
        # Stream that ends without finishReason -> truncated chunk.
        # A silent generator exit is STILL treated as truncation
        # (matching Ollama): for a real httpx SSE response a clean
        # connection close and a network cut are indistinguishable,
        # so the marker is a safety signal, carrying final=True.
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.stream.return_value = _stream_response(_sse_lines([
            {"candidates": [{"content": {"parts": [{"text": "partial"}]}}]},
        ]))
        chunks = list(client.complete_stream(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")])))
        assert chunks[-1].truncated is True
        assert chunks[-1].final is True

    def test_stream_terminal_chunk_final_true(self):
        """The terminal chunk (carrying finishReason) is
        marked final=True; non-terminal chunks are final=False. This lets
        a consumer inspect chunk.final to detect the stream end without
        ambiguity (mock streams that simply end without a network cut)."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.stream.return_value = _stream_response(_sse_lines([
            {"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": " world"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": ""}]}, "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2}},
        ]))
        chunks = list(client.complete_stream(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")])))
        # Non-terminal chunks: final=False
        assert chunks[0].final is False
        assert chunks[1].final is False
        # Terminal chunk: final=True, finish_reason set
        assert chunks[-1].final is True
        assert chunks[-1].finish_reason == "stop"
        # No spurious truncation marker (the terminal chunk ended the stream
        # via the early return, not the finally block).
        assert chunks[-1].truncated is False

    def test_stream_missing_usage_reports_none(self):
        """Missing usageMetadata token counts report None (not 0),
        matching non-streaming _parse_response."""
        client = _make_provider()
        client._transport._client = MagicMock()
        # usageMetadata present but missing promptTokenCount/candidatesTokenCount.
        client._transport._client.stream.return_value = _stream_response(_sse_lines([
            {"candidates": [{"content": {"parts": [{"text": ""}]}, "finishReason": "STOP"}],
             "usageMetadata": {}},
        ]))
        chunks = list(client.complete_stream(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")])))
        usage = chunks[-1].usage
        assert usage is not None
        assert usage["input_tokens"] is None
        assert usage["output_tokens"] is None

    def test_stream_connect_timeout_from_config(self):
        """stream_connect_timeout is configurable. The value reaches the
        httpx.Timeout in complete_stream."""
        client = _make_provider(stream_connect_timeout=12.5, stream_timeout=99.0)
        assert client.stream_connect_timeout == 12.5
        assert client.stream_timeout == 99.0
        # Capture the httpx.Timeout passed to client.stream().
        client._transport._client = MagicMock()
        captured = {}
        def _capture_stream(method, url, **kw):
            captured["timeout"] = kw.get("timeout")
            return _stream_response(_sse_lines([
                {"candidates": [{"content": {"parts": [{"text": "x"}]}, "finishReason": "STOP"}]},
            ]))
        client._transport._client.stream.side_effect = _capture_stream
        list(client.complete_stream(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")])))
        t = captured["timeout"]
        assert t.connect == 12.5
        assert t.read == 99.0

    def test_stream_empty_messages_raises(self):
        client = _make_provider()
        with pytest.raises(LLMKitRequestError):  # validate-first
            list(client.complete_stream(CompletionRequest("gemini-3.6-flash", [])))

    def test_stream_401_raises_pre_stream(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        cm = MagicMock()
        cm.__enter__.return_value.status_code = 401
        cm.__enter__.return_value.text = "unauthorized"
        cm.__enter__.return_value.read = MagicMock()
        client._transport._client.stream.return_value = cm
        with pytest.raises(LLMKitAuthError):
            list(client.complete_stream(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")])))

    def test_stream_transport_error_wrapped(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.stream.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            list(client.complete_stream(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")])))

    def test_stream_empty_tool_calls_is_list_not_none(self):
        """StreamChunk.tool_calls must be an empty list, not None, when no tool calls."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.stream.return_value = _stream_response(_sse_lines([
            {"candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}]},
        ]))
        chunks = list(client.complete_stream(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")])))
        for chunk in chunks:
            assert chunk.tool_calls is not None
            assert isinstance(chunk.tool_calls, list)
            assert len(chunk.tool_calls) == 0


# -- embeddings ------------------------------------------------------------


class TestGeminiEmbed:
    def test_embed_single_text(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"embedding": {"values": [0.1, 0.2, 0.3]}},
        )
        result = client.embed("text-embedding-004", ["hello"])
        assert len(result) == 1
        assert result[0] == [0.1, 0.2, 0.3]
        # Verify it used embedContent (not batchEmbedContents)
        url = client._transport._client.post.call_args.args[0]
        assert url.endswith(":embedContent")

    def test_embed_batch(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"embeddings": [
                {"values": [0.1, 0.2]},
                {"values": [0.3, 0.4]},
            ]},
        )
        result = client.embed("text-embedding-004", ["first", "second"])
        assert len(result) == 2
        assert result[0] == [0.1, 0.2]
        assert result[1] == [0.3, 0.4]
        # Verify it used batchEmbedContents
        url = client._transport._client.post.call_args.args[0]
        assert url.endswith(":batchEmbedContents")
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert len(payload["requests"]) == 2

    def test_embed_empty(self):
        client = _make_provider()
        result = client.embed("text-embedding-004", [])
        assert result == []

    def test_embed_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(401, text="unauthorized")
        with pytest.raises(LLMKitAuthError):
            client.embed("text-embedding-004", ["hello"])


# -- list_models -----------------------------------------------------------


class TestGeminiListModels:
    def test_list_models_full(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(
            200,
            {
                "models": [
                    {
                        "name": "models/gemini-3.6-flash",
                        "displayName": "Gemini 3.6 Flash",
                        "inputTokenLimit": 1048576,
                        "outputTokenLimit": 65536,
                        "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"],
                    },
                    {
                        "name": "models/text-embedding-004",
                        "displayName": "Text Embedding 004",
                        "inputTokenLimit": 2048,
                        "outputTokenLimit": 2048,
                        "supportedGenerationMethods": ["embedContent"],
                    },
                ]
            },
        )
        from llmkit.model_resolve import compose

        entries = [compose("gemini", e.id, e) for e in client.list_models_full()]
        assert len(entries) == 2

        flash = entries[0]
        assert flash.id == "gemini-3.6-flash"
        assert flash.provider == "gemini"
        assert flash.family == "gemini"
        assert flash.display_name == "Gemini 3.6 Flash"
        assert flash.context_window == 1048576
        assert flash.max_output_tokens == 65536
        assert flash.capabilities["completion"] is True
        assert flash.capabilities["vision"] is True
        assert flash.capabilities["structured_output"] is True
        assert flash.capabilities["tool_use"] is True  # "flash" in id

        embed = entries[1]
        assert embed.id == "text-embedding-004"
        assert embed.capabilities["completion"] is False
        assert embed.capabilities["embedding"] is True

    def test_list_models_returns_sorted_ids(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(
            200,
            {
                "models": [
                    {"name": "models/gemini-2.5-pro"},
                    {"name": "models/gemini-2.5-flash"},
                    {"name": "models/gemini-3.6-flash"},
                ]
            },
        )
        ids = client.list_models()
        assert ids == ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-3.6-flash"]

    def test_list_models_cached(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(
            200, {"models": [{"name": "models/gemini-3.6-flash"}]},
        )
        client.list_models_full()
        client.list_models_full()
        client._transport._client.get.assert_called_once()

    def test_list_models_pro_thinking(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(
            200,
            {
                "models": [
                    {
                        "name": "models/gemini-3.1-pro-preview",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                ]
            },
        )
        from llmkit.model_resolve import compose

        entries = [compose("gemini", e.id, e) for e in client.list_models_full()]
        assert entries[0].capabilities["thinking"] is True
        assert entries[0].capabilities["tool_use"] is True  # Pro models support tools too

    def test_bundled_context_window_fallback(self):
        """When API response lacks inputTokenLimit, bundled JSON is used."""
        from llmkit.providers.gemini.models import translate_gemini_entry
        entry = {
            "name": "models/gemini-3.6-flash",
            "displayName": "Gemini 3.6 Flash",
            "supportedGenerationMethods": ["generateContent"],
            # No inputTokenLimit / outputTokenLimit
        }
        from llmkit.model_resolve import compose

        info = compose("gemini", "gemini-3.6-flash", translate_gemini_entry(entry))
        assert info.context_window == 1048576  # from bundled JSON
        assert info.max_output_tokens == 65536  # bundled row fills the gap

    def test_bundled_context_window_unknown_model(self):
        """Unknown model with no API token limit gets None (not in bundled JSON)."""
        from llmkit.providers.gemini.models import translate_gemini_entry
        entry = {
            "name": "models/some-future-model-9999",
            "supportedGenerationMethods": ["generateContent"],
        }
        info = translate_gemini_entry(entry)
        assert info.context_window is None

    def test_api_token_limit_takes_precedence(self):
        """API response inputTokenLimit takes precedence over bundled JSON."""
        from llmkit.providers.gemini.models import translate_gemini_entry
        entry = {
            "name": "models/gemini-2.5-flash",
            "inputTokenLimit": 999999,
            "outputTokenLimit": 111111,
            "supportedGenerationMethods": ["generateContent"],
        }
        info = translate_gemini_entry(entry)
        assert info.context_window == 999999  # API value wins
        assert info.max_output_tokens == 111111


# -- async -----------------------------------------------------------------


class TestGeminiAsync:
    def test_async_complete(self):
        client = _make_provider()
        client._transport._async_client = MagicMock()
        resp = MagicMock()
        resp.status_code = 200
        resp.text = json.dumps({
            "candidates": [{"content": {"parts": [{"text": "async hi"}]}, "finishReason": "STOP"}],
        })
        resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "async hi"}]}, "finishReason": "STOP"}],
        }
        client._transport._async_client.post = AsyncMock(return_value=resp)
        import asyncio
        result = asyncio.run(client.acomplete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]),
        ))
        assert result.text == "async hi"
        assert result.provider == "gemini"

    def test_async_embed_batch(self):
        client = _make_provider()
        resp = MagicMock()
        resp.status_code = 200
        resp.text = json.dumps({"embeddings": [{"values": [0.1]}, {"values": [0.2]}]})
        resp.json.return_value = {"embeddings": [{"values": [0.1]}, {"values": [0.2]}]}
        client._transport._async_client = MagicMock()
        client._transport._async_client.post = AsyncMock(return_value=resp)
        import asyncio
        result = asyncio.run(client.aembed("text-embedding-004", ["a", "b"]))
        assert len(result) == 2
        assert result[0] == [0.1]
        assert result[1] == [0.2]

    def test_async_stream(self):
        client = _make_provider()
        # acomplete_stream acquires the async client via
        # ``_get_async_client()`` (lazy double-checked) instead of
        # touching ``self._transport._async_client`` directly. We patch
        # ``_get_async_client`` so the lazy init isn't exercised (which
        # would build a real httpx.AsyncClient).
        client._transport.async_client = MagicMock(return_value=MagicMock(
            stream=MagicMock(return_value=_async_stream_response(_sse_lines([
                {"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]},
                {"candidates": [{"content": {"parts": [{"text": ""}]}, "finishReason": "STOP"}],
                 "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1}},
            ]))))
        )
        import asyncio

        async def _run():
            chunks = []
            async for chunk in client.acomplete_stream(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")])):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(_run())
        assert chunks[0].text == "Hello"
        assert chunks[-1].finish_reason == "stop"
        assert chunks[-1].final is True
        assert chunks[-1].usage == {"input_tokens": 1, "output_tokens": 1, "cached_input_tokens": None, "cache_creation_input_tokens": None, "reasoning_tokens": None}


# -- close -----------------------------------------------------------------


class TestGeminiClose:
    def test_close_closes_client(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client.close()
        client._transport._client.close.assert_called_once()


# -- transport errors ------------------------------------------------------


class TestGeminiTransportErrors:
    def test_complete_transport_error_wrapped(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]))

    def test_embed_transport_error_wrapped(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.embed("text-embedding-004", ["hi"])

    def test_list_models_transport_error_wrapped(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.list_models_full()


# -- thinkingConfig passthrough ------------------------------------


class TestGeminiThinkingConfig:
    def test_thinking_config_passthrough(self):
        """thinkingConfig is placed inside generationConfig."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        thinking_config = {"thinkingBudget": 0}
        client.complete(
            CompletionRequest("gemini-2.5-pro", [Message(Role.USER, "hi")],
            options={"thinkingConfig": thinking_config}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["generationConfig"]["thinkingConfig"] == thinking_config

    def test_thinking_config_dynamic_budget(self):
        """thinkingConfig with thinkingBudget=-1 (dynamic) is passed through."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-2.5-pro", [Message(Role.USER, "hi")],
            options={"thinkingConfig": {"thinkingBudget": -1}}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["generationConfig"]["thinkingConfig"]["thinkingBudget"] == -1

    def test_thinking_config_not_set_when_absent(self):
        """No thinkingConfig in generationConfig when not in options."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]))
        payload = client._transport._client.post.call_args.kwargs["json"]
        gc = payload.get("generationConfig", {})
        assert "thinkingConfig" not in gc


# -- safetySettings passthrough ------------------------------------


class TestGeminiSafetySettings:
    def test_safety_settings_passthrough(self):
        """safetySettings is placed as a top-level field in the payload."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        safety = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"},
        ]
        client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")],
            options={"safetySettings": safety}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["safetySettings"] == safety
        # safetySettings should NOT be inside generationConfig.
        gc = payload.get("generationConfig", {})
        assert "safetySettings" not in gc

    def test_safety_settings_not_set_when_absent(self):
        """No safetySettings in payload when not in options."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert "safetySettings" not in payload

    def test_safety_settings_snake_case_top_level(self):
        """snake_case safety_settings must go to top-level, not inside generationConfig."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        safety = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        ]
        client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")],
            options={"safety_settings": safety}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["safetySettings"] == safety
        gc = payload.get("generationConfig", {})
        assert "safetySettings" not in gc


# -- store passthrough ---------------------------------------------


class TestGeminiStore:
    def test_store_passthrough(self):
        """store is placed as a top-level field in the payload."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")],
            options={"store": False}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["store"] is False

    def test_store_true_passthrough(self):
        """store=True is also forwarded."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")],
            options={"store": True}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["store"] is True

    def test_store_not_set_when_absent(self):
        """No store in payload when not in options."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")]))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert "store" not in payload


# -- Google Search grounding tool passthrough ---------------------


class TestGeminiGoogleSearchGrounding:
    def test_google_search_tool_passthrough(self):
        """tools containing {'googleSearch': {}} is passed through as-is."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "search result"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "search for X")],
            tools=[{"googleSearch": {}}]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert "tools" in payload
        # The googleSearch dict should be in the tools array as-is.
        assert {"googleSearch": {}} in payload["tools"]

    def test_google_search_retrieval_tool_passthrough(self):
        """tools containing {'googleSearchRetrieval': {...}} is passed through."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "search result"}]}, "finishReason": "STOP"}]}
        )
        retrieval_tool = {"googleSearchRetrieval": {"maxAttributions": 5}}
        client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "search for X")],
            tools=[retrieval_tool]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert retrieval_tool in payload["tools"]

    def test_google_search_alongside_function_tools(self):
        """googleSearch tool and function declarations can coexist."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
        )
        client.complete(
            CompletionRequest("gemini-3.6-flash", [Message(Role.USER, "hi")],
            tools=[
                {"googleSearch": {}},
                Tool(name="get_weather", description="x", parameters={}),
            ]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert "tools" in payload
        # The googleSearch dict should be first (preserving order).
        assert payload["tools"][0] == {"googleSearch": {}}
        # The function declaration should be in a tools entry with functionDeclarations.
        assert "functionDeclarations" in payload["tools"][1]
        assert payload["tools"][1]["functionDeclarations"][0]["name"] == "get_weather"

# --- THE GEMINI 400 (the tool-parameter sanitizer) ----------------

def test_tools_to_gemini_strips_additional_properties():
    """Gemini's
    tool-parameter schema is an OpenAPI SUBSET that rejects
    additionalProperties (HTTP 400, unknown field) -- the
    converter must strip unsupported keys before shipping."""
    from llmkit.providers.gemini.convert import _tools_to_gemini
    from llmkit.types import Tool

    t = Tool(
        name="sample",
        description="a schema with the OpenAI strict-mode key",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "nested": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "additionalProperties": False,
                },
            },
            "additionalProperties": False,
        })
    shipped = _tools_to_gemini([t])
    decl = shipped["functionDeclarations"][0]
    assert "additionalProperties" not in str(decl), \
        "the sanitize ships no additionalProperties, top level or nested"
    # the MEANING survives the strip: type/properties/nested shapes ride
    assert decl["parameters"]["properties"]["path"] == {"type": "string"}
    assert "properties" in decl["parameters"]["properties"]["nested"]


def test_tools_to_gemini_keeps_supported_keys():
    """The strip is SURGICAL: supported OpenAPI keys ride whole
    (type, properties, required, enum, description, items,
    format, nullable) -- a sanitize that flattened schemas would
    gut the tools (test_022's shapes must keep working)."""
    from llmkit.providers.gemini.convert import _tools_to_gemini
    from llmkit.types import Tool

    t = Tool(
        name="rich",
        description="supported keys survive",
        parameters={
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["a", "b"],
                         "description": "the mode"},
                "count": {"type": "integer", "format": "int64"},
                "kids": {"type": "array",
                         "items": {"type": "string"}},
            },
            "required": ["mode"],
        })
    decl = _tools_to_gemini([t])["functionDeclarations"][0]
    p = decl["parameters"]
    assert p["required"] == ["mode"]
    assert p["properties"]["mode"]["enum"] == ["a", "b"]
    assert p["properties"]["count"]["format"] == "int64"
    assert p["properties"]["kids"]["items"] == {"type": "string"}


def test_tools_to_gemini_treats_properties_keys_as_names():
    """The properties value is a NAME map, not a schema object: its
    keys are property names (a parameter named additionalProperties or
    oneOf is legal and rides whole); the strip/compose faces fire on
    schema objects only."""
    from llmkit.providers.gemini.convert import _tools_to_gemini
    from llmkit.types import Tool

    t = Tool(
        name="tricky",
        description="property names collide with schema metadata",
        parameters={
            "type": "object",
            "properties": {
                "additionalProperties": {"type": "string"},
                "oneOf": {"type": "integer"},
                "patternProperties": {
                    "type": "object",
                    "properties": {
                        "$schema": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            },
        },
    )
    decl = _tools_to_gemini([t])["functionDeclarations"][0]
    props = decl["parameters"]["properties"]
    # colliding NAMES ride whole
    assert props["additionalProperties"] == {"type": "string"}
    assert props["oneOf"] == {"type": "integer"}
    # the VALUE walks as a schema: its own metadata keys strip,
    # its nested names stay verbatim
    assert props["patternProperties"]["type"] == "object"
    assert props["patternProperties"]["properties"] == {
        "$schema": {"type": "string"},
    }
    assert "additionalProperties" not in props["patternProperties"]


def test_tools_to_gemini_law_positions():
    """The sanitize law's positions: data-value keys ride verbatim
    whatever their shape (a composition-shaped default is legal
    data); a composition key on a property VALUE refuses typed;
    $defs strips as boundary metadata; dependentSchemas refuses as
    semantic composition."""
    from llmkit import LLMKitRequestError
    from llmkit.providers.gemini.convert import _tools_to_gemini
    from llmkit.types import Tool

    t = Tool(
        name="positions",
        description="law position faces",
        parameters={
            "type": "object",
            "properties": {
                "mode": {
                    "type": "object",
                    "default": {"oneOf": 1},
                    "$defs": {"x": {"type": "string"}},
                },
            },
        },
    )
    mode = _tools_to_gemini([t])["functionDeclarations"][0][
        "parameters"]["properties"]["mode"]
    # data values ride verbatim; $defs strips
    assert mode["default"] == {"oneOf": 1}
    assert "$defs" not in mode

    with pytest.raises(LLMKitRequestError, match="anyOf"):
        _tools_to_gemini([Tool(
            name="bad-compose", description="d",
            parameters={"type": "object",
                        "properties": {"x": {"anyOf": []}}})])
    with pytest.raises(LLMKitRequestError, match="dependentSchemas"):
        _tools_to_gemini([Tool(
            name="bad-dep", description="d",
            parameters={"type": "object", "dependentSchemas": {}})])
    """The pagination URL is rebuilt per page,
    so it ALWAYS takes '?' -- the old sep check inspected the previous
    url, breaking page 2+ of any three-page catalog."""

    def test_three_page_catalog_paginates(self):
        client = _make_provider()
        page1 = {"models": [{"name": "models/a-1", "inputTokenLimit": 1,
                             "supportedGenerationMethods": ["generateContent"]}],
                 "nextPageToken": "T1"}
        page2 = {"models": [{"name": "models/b-2", "inputTokenLimit": 2,
                             "supportedGenerationMethods": ["generateContent"]}],
                 "nextPageToken": "T2"}
        page3 = {"models": [{"name": "models/c-3", "inputTokenLimit": 3,
                             "supportedGenerationMethods": ["generateContent"]}]}
        responses = [_mock_response(200, page1), _mock_response(200, page2),
                     _mock_response(200, page3)]
        client._transport._client = MagicMock()
        client._transport._client.get.side_effect = responses
        infos = client.list_models_full()
        names = [i.id for i in infos]
        assert names == ["a-1", "b-2", "c-3"], names
        # Every fetch URL is well-formed: '?' before pageToken.
        for c in client._transport._client.get.call_args_list:
            url = c.args[0] if c.args else c.kwargs["url"]
            assert "pageToken=" not in url.split("?")[0], url
            if "pageToken" in url:
                assert url.split("?")[-1].startswith("pageToken="), url


def test_gemini_pagination_refuses_when_the_server_never_terminates():
    """A listing that never clears nextPageToken refuses typed at the
    100-page bound (a broken listing endpoint must not loop forever)."""
    client = _make_provider()
    endless = [
        _mock_response(200, {"models": [], "nextPageToken": f"T{i}"})
        for i in range(101)
    ]
    client._transport._client = MagicMock()
    client._transport._client.get.side_effect = endless
    with pytest.raises(
        LLMKitProviderError, match="never cleared nextPageToken"
    ):
        client.list_models_full()


def test_gemini_listing_malformed_body_raises_typed_error():
    """A 200 whose top level is not a JSON object raises the
    transport's typed error ("Expected a JSON object response"),
    never a raw AttributeError from the dict reads (the transport
    contract owns the listing top-level shape)."""
    client = _make_provider()
    client._transport._client = MagicMock()
    client._transport._client.get.return_value = _mock_response(200, [1, 2, 3])
    with pytest.raises(
        LLMKitProviderError, match="Expected a JSON object response"
    ):
        client.list_models_full()


def test_gemini_listing_skips_one_malformed_entry(caplog):
    """One malformed entry -- a bad field type or a non-object row --
    skips alone under a WARNING naming the defect; the walk
    continues and the listing keeps its whole healthy face."""
    import logging
    client = _make_provider()
    pages = [_mock_response(200, {"models": [
        {"name": "models/good-a", "inputTokenLimit": 1,
         "supportedGenerationMethods": ["generateContent"]},
        "oops",
        {"name": 123},
        {"name": "models/good-b", "inputTokenLimit": 2,
         "supportedGenerationMethods": ["generateContent"]},
    ]})]
    client._transport._client = MagicMock()
    client._transport._client.get.side_effect = pages
    with caplog.at_level(logging.WARNING, logger="llmkit.providers.gemini"):
        infos = client.list_models_full()
    assert [m.id for m in infos] == ["good-a", "good-b"]
    assert any(
        "skipped a malformed entry" in r.message for r in caplog.records
    )


def test_gemini_embed_refuses_a_direct_input_type():
    """The ABC signature carries input_type; the Gemini API has no
    query/document concept, and the client gate refuses it there
    before the provider runs. A direct provider-level call refuses
    typed instead of dropping the value silently."""
    from llmkit import LLMKitRequestError

    client = _make_provider()
    with pytest.raises(LLMKitRequestError, match="input_type"):
        client.embed("text-embedding-004", ["hello"], input_type="query")
    import asyncio

    with pytest.raises(LLMKitRequestError, match="input_type"):
        asyncio.run(
            client.aembed("text-embedding-004", ["a"], input_type="document"))


def test_gemini_schema_walk_refuses_deeper_than_the_bound_or_cyclic():
    """The schema walk is depth-bounded like the message payload walk:
    a dict nested past the bound (or self-referential) refuses typed,
    never a bare RecursionError from inside the provider (the raw-dict
    tool form carries no Tool-level serialization gate)."""
    from llmkit.errors import LLMKitRequestError
    from llmkit.providers.gemini.convert import _sanitize_gemini_schema

    deep: dict = {}
    node = deep
    for _ in range(150):
        node["k"] = {}
        node = node["k"]
    with pytest.raises(LLMKitRequestError, match="schema walk depth"):
        _sanitize_gemini_schema(deep)

    cyclic: dict = {}
    cyclic["self"] = cyclic
    with pytest.raises(LLMKitRequestError, match="schema walk depth"):
        _sanitize_gemini_schema(cyclic)


def test_gemini_listing_list_body_raises_typed_at_the_provider_layer():
    """Defense-in-depth for list_models_full: the sync transport
    already refuses a non-object listing body (\"Expected a JSON
    object response\"); this pin proves the provider-level guard
    answers the same law when parse_json is taught to return what it
    read (a client double's face)."""
    client = _make_provider()
    mock_t = MagicMock()
    mock_t.get.return_value = _mock_response(200, [1, 2, 3])
    mock_t.parse_json.return_value = [1, 2, 3]
    client._transport = mock_t
    with pytest.raises(LLMKitProviderError, match="expected a JSON object"):
        client.list_models_full()


def test_gemini_listing_models_field_refuses_non_list():
    """A dict body whose 'models' value is not a list refuses typed
    with the same named shape (the envelope law's field face) -- a
    scalar or object 'models' never rides the extend loop."""
    client = _make_provider()
    mock_t = MagicMock()
    mock_t.get.return_value = _mock_response(200, {"models": 3})
    mock_t.parse_json.return_value = {"models": 3}
    client._transport = mock_t
    with pytest.raises(LLMKitProviderError, match="'models' must be a list"):
        client.list_models_full()
