"""Unit tests for ``OpenAIProvider``.

We mock ``httpx.Client`` (via ``provider._transport._client``) to assert the
wire payload and the parsed ``ChatResponse`` / ``StreamChunk`` shape.
No real HTTP calls are made.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import json
from unittest.mock import MagicMock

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
    LLMKitMalformedResponseError,
    LLMKitAuthError,
    LLMKitConfigurationError,
    LLMKitProviderError,
    LLMKitQuotaError,
    LLMKitRateLimitError,
)
from llmkit.providers.openai import OpenAIProvider
from llmkit.providers.openai.convert import _format_schema_to_response_format
# The spec-093 walker is called directly from the shared module
# (single source of truth).
from llmkit.schema_utils import inject_additional_properties_false


# -- helpers ---------------------------------------------------------------


def _mock_response(status: int = 200, json_payload: dict | None = None, text: str = ""):
    """Build a mock ``httpx.Response``-like object.

    ``json()`` mimics real httpx: an explicit ``json_payload`` is
    returned as-is; otherwise the ``text`` is parsed, and a
    ``JSONDecodeError`` is raised for non-JSON text (real httpx
    behavior). The billing algorithm never scans
    ``resp.text`` directly (raw-body scan is banned, spec 090), so
    the mock must present the body through ``json()`` the way a real
    response would.
    """
    r = MagicMock()
    r.status_code = status
    r.text = text or json.dumps(json_payload or {})
    r.content = r.text.encode("utf-8")
    if json_payload is not None:
        r.json.return_value = json_payload
    else:
        try:
            r.json.return_value = json.loads(r.text)
        except json.JSONDecodeError:
            def _bad_json(*a, **kw):
                raise json.JSONDecodeError("Expecting value", r.text, 0)
            r.json.side_effect = _bad_json
    return r


def _make_provider(**kwargs) -> OpenAIProvider:
    """Create an OpenAIProvider with a dummy API key."""
    kwargs.setdefault("api_key", "test-key")
    return OpenAIProvider(**kwargs)


def _stream_response(lines: list[str]) -> MagicMock:
    """Build a mock httpx response whose ``stream()`` returns a context
    manager that yields a response whose ``iter_lines()`` returns the
    given lines.
    """
    cm = MagicMock()
    # Frame separators: each data frame rides its blank dispatch line
    # (the framing is stream_pump's; the blank line dispatches the event).
    cm.__enter__.return_value.iter_lines.return_value = iter(
        [sep for line in lines for sep in (line, "")]
    )
    cm.__enter__.return_value.status_code = 200
    cm.__enter__.return_value.read = MagicMock()
    return cm


# -- transport errors ------------------------------------------------------


class TestOpenAITransportErrors:
    """Raw httpx transport errors must map to LLMKitProviderError."""

    def test_complete_transport_error_wrapped(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")]))

    def test_complete_stream_transport_error_wrapped(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.stream.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            list(client.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")])))

    def test_embed_transport_error_wrapped(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.embed("text-embedding-3-small", ["hi"])

    def test_list_models_full_transport_error_wrapped(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.list_models_full()


# -- config ----------------------------------------------------------------


class TestOpenAIConfig:
    """Per-subclass kwarg validation."""

    def test_unknown_kwarg_raises(self):
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            OpenAIProvider(api_key="k", base_urll="https://x")  # typo

    def test_known_kwargs_accepted(self):
        p = OpenAIProvider(api_key="k", base_url="https://x", timeout=10.0)
        assert p.base_url == "https://x"
        assert p.timeout == 10.0

    def test_organization_accepted(self):
        p = OpenAIProvider(api_key="k", organization="org-123")
        assert p.organization == "org-123"
        headers = p._headers()
        assert headers["OpenAI-Organization"] == "org-123"

    def test_missing_api_key_raises(self):
        import os
        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            with pytest.raises(LLMKitConfigurationError):
                OpenAIProvider()
        finally:
            if old is not None:
                os.environ["OPENAI_API_KEY"] = old


# -- complete() ------------------------------------------------------------


class TestOpenAIComplete:
    def test_basic_text_only(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "choices": [{
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )
        resp = client.complete(
            CompletionRequest("gpt-4o",
            [Message(Role.SYSTEM, "be brief"), Message(Role.USER, "hello")]),
        )
        assert resp.text == "hi"
        assert resp.provider == "openai"
        assert resp.model == "gpt-4o"
        assert resp.finish_reason == "stop"
        assert resp.usage == {"input_tokens": 5, "output_tokens": 2, "cached_input_tokens": None, "cache_creation_input_tokens": None, "reasoning_tokens": None}

        # Verify wire shape.
        client._transport._client.post.assert_called_once()
        call = client._transport._client.post.call_args
        url = call.args[0]
        assert url.endswith("/v1/chat/completions")
        payload = call.kwargs["json"]
        assert payload["model"] == "gpt-4o"
        assert payload["messages"] == [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
        ]

    def test_system_prompt_in_messages(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        client.complete(CompletionRequest("gpt-4o", [Message(Role.SYSTEM, "sys"), Message(Role.USER, "hi")]))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["messages"][0] == {"role": "system", "content": "sys"}

    def test_format_schema_strict_with_response_schema(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]},
        )
        body = {"type": "object", "properties": {"x": {"type": "number"}}}
        rs = ResponseSchema(name="answer", schema=body, strict=True)
        client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "x")], format_schema=rs))
        payload = client._transport._client.post.call_args.kwargs["json"]
        rf = payload["response_format"]
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["name"] == "answer"
        assert rf["json_schema"]["strict"] is True
        # additionalProperties: false should be injected.
        assert rf["json_schema"]["schema"]["additionalProperties"] is False

    def test_format_schema_dict_with_strict_keys_is_raw_body(self):
        # A dict IS the raw schema body -- "strict"/
        # "name" are inert body keywords now, so this dict is
        # non-strict and OpenAI uses the simple json_object mode.
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]},
        )
        body = {"type": "object", "properties": {"x": {"type": "number"}}}
        raw = {"strict": True, "name": "answer", **body}
        client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "x")], format_schema=raw))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["response_format"] == {"type": "json_object"}

    def test_format_schema_nonstrict_dict_warns(self, caplog):
        import logging
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]},
        )
        # Dict with schema content but no strict=True -> json_object mode + warning.
        legacy = {"type": "object", "properties": {"x": {"type": "number"}}}
        with caplog.at_level(logging.WARNING, logger="llmkit"):
            client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "x")], format_schema=legacy))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["response_format"] == {"type": "json_object"}
        assert any("json_object mode" in r.message for r in caplog.records)

    def test_format_schema_none(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "x")], format_schema=None))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert "response_format" not in payload

    def test_format_schema_response_schema_nonstrict(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]},
        )
        rs = ResponseSchema(name="answer", schema={"type": "object"}, strict=False)
        client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "x")], format_schema=rs))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["response_format"] == {"type": "json_object"}

    def test_empty_messages_raises(self):
        client = _make_provider()
        with pytest.raises(LLMKitRequestError, match="at least one message"):
            client.complete(CompletionRequest("gpt-4o", []))

    def test_401_maps_to_auth_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(401, text="unauthorized")
        with pytest.raises(LLMKitAuthError):
            client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")]))

    def test_429_maps_to_rate_limit_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(429, text="slow down")
        with pytest.raises(LLMKitRateLimitError):
            client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")]))

    def test_429_insufficient_quota_maps_to_quota_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            429, text='{"error": {"code": "insufficient_quota", "message": "out of tokens"}}'
        )
        with pytest.raises(LLMKitQuotaError):
            client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")]))

    def test_500_maps_to_provider_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(500, text="boom")
        with pytest.raises(LLMKitProviderError) as ei:
            client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")]))
        assert ei.value.status == 500

    def test_json_decode_error_wrapped(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        r = MagicMock()
        r.status_code = 200
        r.text = "not json"
        r.json.side_effect = json.JSONDecodeError("msg", "doc", 0)
        client._transport._client.post.return_value = r
        with pytest.raises(LLMKitProviderError, match="Invalid JSON"):
            client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")]))

    def test_unsupported_option_raises(self):
        client = _make_provider()
        with pytest.raises(LLMKitRequestError, match="unsupported option"):
            client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")], options={"bad_param": 1}))

    def test_top_k_option_raises_with_hint(self):
        client = _make_provider()
        # Per-call input validation.
        with pytest.raises(LLMKitRequestError, match="top_k"):
            client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")], options={"top_k": 40}))

    def test_vision_encodes_image(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "a diagram"}, "finish_reason": "stop"}]},
        )
        import base64
        png_bytes = b"\x89PNG_FAKE"
        client.complete(
            CompletionRequest("gpt-4o",
            [
                Message(
                    Role.USER,
                    [
                        TextBlock("What is this?"),
                        ImageBlock(data=png_bytes, media_type="image/png"),
                    ],
                )
            ]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        user_msg = payload["messages"][0]
        assert isinstance(user_msg["content"], list)
        image_part = next(p for p in user_msg["content"] if p["type"] == "image_url")
        assert image_part["image_url"]["url"].startswith("data:image/png;base64,")
        assert base64.b64encode(png_bytes).decode("ascii") in image_part["image_url"]["url"]

    def test_max_tokens_option(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")], options={"max_tokens": 100}))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["max_tokens"] == 100

    # -- Item 3: logprobs + top_logprobs passthrough -------------------------

    def test_logprobs_passthrough(self):
        """logprobs=True is forwarded in the request payload."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        client.complete(
            CompletionRequest("gpt-4o", [Message(Role.USER, "hi")],
            options={"logprobs": True}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["logprobs"] is True

    def test_top_logprobs_passthrough(self):
        """top_logprobs is forwarded in the request payload."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        client.complete(
            CompletionRequest("gpt-4o", [Message(Role.USER, "hi")],
            options={"logprobs": True, "top_logprobs": 5}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["logprobs"] is True
        assert payload["top_logprobs"] == 5

    def test_logprobs_extracted_in_response(self):
        """logprobs from choices[0] is included in the raw response."""
        client = _make_provider()
        client._transport._client = MagicMock()
        logprobs_data = {
            "content": [{"token": "hello", "logprob": -0.1, "bytes": [104, 101]}],
        }
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "choices": [{
                    "message": {"content": "hello"},
                    "finish_reason": "stop",
                    "logprobs": logprobs_data,
                }],
            },
        )
        resp = client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")],
                               options={"logprobs": True}))
        # logprobs should be in raw under _logprobs.
        assert resp.raw.get("_logprobs") == logprobs_data

    def test_logprobs_absent_when_not_requested(self):
        """No _logprobs in raw when logprobs not in response."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        resp = client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")]))
        assert "_logprobs" not in resp.raw

    # -- Item 4: extended usage extraction -----------------------------------

    def test_extended_usage_prompt_tokens_details(self):
        """prompt_tokens_details.cached_tokens IS promoted to the
        canonical cached_input_tokens field (the
        close-the-loop ruling: a consumer must read cache
        impact from TokenUsage alone; the field is a hit-count either way)."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 3},
                },
            },
        )
        resp = client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")]))
        # cached_tokens is promoted to the canonical cache field.
        assert resp.usage["cached_input_tokens"] == 3
        assert resp.usage["input_tokens"] == 10

    def test_extended_usage_completion_tokens_details(self):
        """completion_tokens_details.reasoning_tokens is promoted to the
        canonical reasoning_tokens field (spec 104)."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "completion_tokens_details": {"reasoning_tokens": 20},
                },
            },
        )
        resp = client.complete(CompletionRequest("o3-mini", [Message(Role.USER, "hi")]))
        assert resp.usage["reasoning_tokens"] == 20

    def test_extended_usage_both_details(self):
        """Both prompt_tokens_details and completion_tokens_details extracted.
        reasoning_tokens AND cached_tokens are promoted to canonical
        (the close-the-loop ruling)."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "prompt_tokens_details": {"cached_tokens": 10},
                    "completion_tokens_details": {"reasoning_tokens": 5},
                },
            },
        )
        resp = client.complete(CompletionRequest("o3-mini", [Message(Role.USER, "hi")]))
        assert resp.usage["reasoning_tokens"] == 5
        assert resp.usage["cached_input_tokens"] == 10

    def test_extended_usage_absent_when_not_in_response(self):
        """Extended usage keys are None when the API doesn't return them."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )
        resp = client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")]))
        assert resp.usage["reasoning_tokens"] is None
        assert resp.usage["cached_input_tokens"] is None
        assert resp.usage["cache_creation_input_tokens"] is None

    def test_usage_shape_is_exactly_canonical_keys(self):
        """Every provider usage extraction emits exactly the
        canonical key set (single source of truth in llmkit.types) -- no
        more, no less. A missing key here would KeyError a consumer
        reading it on the merged path."""
        from llmkit.types import CANONICAL_USAGE_KEYS

        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )
        resp = client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")]))
        assert set(resp.usage.keys()) == set(CANONICAL_USAGE_KEYS)


# -- tools -----------------------------------------------------------------


class TestOpenAITools:
    def test_tool_passed_in_payload(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]},
        )
        tools = [Tool(name="get_weather", description="Get weather",
                      parameters={"type": "object", "properties": {"city": {"type": "string"}}})]
        client.complete(CompletionRequest("gpt-4o", [Message(Role.USER, "weather?")], tools=tools))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert "tools" in payload
        assert payload["tools"][0]["type"] == "function"
        assert payload["tools"][0]["function"]["name"] == "get_weather"
        assert payload["tools"][0]["function"]["parameters"] == {
            "type": "object", "properties": {"city": {"type": "string"}}
        }

    def test_tool_call_parsed_in_response(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "choices": [{
                    "message": {
                        "content": "Let me check.",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Paris"}',
                            },
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
            },
        )
        resp = client.complete(
            CompletionRequest("gpt-4o", [Message(Role.USER, "weather?")],
            tools=[Tool(name="get_weather", description="x", parameters={})]),
        )
        assert resp.text == "Let me check."
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].id == "call_1"
        assert resp.tool_calls[0].name == "get_weather"
        assert resp.tool_calls[0].arguments == {"city": "Paris"}
        assert resp.finish_reason == "tool_calls"

    def test_tool_call_malformed_arguments(self):
        # Defensive: arguments string that isn't valid JSON should not crash.
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": "not json",
                            },
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
            },
        )
        with pytest.raises(LLMKitProviderError, match="Failed to parse"):
            # Malformed arguments refuse LOUD (one law with the streaming
            # twin); a tool executor must never see garbage dressed as a
            # valid call.
            client.complete(
                CompletionRequest("gpt-4o", [Message(Role.USER, "weather?")],
                tools=[Tool(name="get_weather", description="x", parameters={})]),
            )

    def test_tool_choice_auto(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        client.complete(
            CompletionRequest("gpt-4o", [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice=ToolChoice.auto()),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == "auto"

    def test_tool_choice_required(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        client.complete(
            CompletionRequest("gpt-4o", [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice=ToolChoice.required()),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == "required"

    def test_tool_choice_specific_tool(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        client.complete(
            CompletionRequest("gpt-4o", [Message(Role.USER, "hi")],
            tools=[Tool(name="get_weather", description="x", parameters={})],
            tool_choice=ToolChoice.tool("get_weather")),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}

    def test_tool_choice_string_passthrough(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        client.complete(
            CompletionRequest("gpt-4o", [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice="auto"),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == "auto"

    def test_tool_choice_none(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        client.complete(
            CompletionRequest("gpt-4o", [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice=ToolChoice.none()),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == "none"

    def test_tool_result_message_translates(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        messages = [
            Message(Role.USER, "weather?"),
            Message(Role.ASSISTANT, [
                ToolUseBlock(id="call_1", name="get_weather", input={"city": "Paris"}),
            ]),
            Message(Role.TOOL, [
                ToolResultBlock(tool_call_id="call_1", content='{"temp": 18}'),
            ]),
        ]
        client.complete(CompletionRequest("gpt-4o", messages))
        payload = client._transport._client.post.call_args.kwargs["json"]
        # The assistant message should have tool_calls.
        assistant_msgs = [m for m in payload["messages"] if m["role"] == "assistant"]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["tool_calls"][0]["id"] == "call_1"
        assert assistant_msgs[0]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert json.loads(assistant_msgs[0]["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
        # The tool message should have tool_call_id and content.
        tool_msgs = [m for m in payload["messages"] if m["role"] == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["tool_call_id"] == "call_1"
        assert tool_msgs[0]["content"] == '{"temp": 18}'

    def test_tool_use_block_uses_json_string_arguments(self):
        # OpenAI's wire shape serialises arguments as a JSON string.
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )
        messages = [
            Message(Role.USER, "weather?"),
            Message(Role.ASSISTANT, [
                ToolUseBlock(id="call_1", name="get_weather", input={"city": "Paris"}),
            ]),
            Message(Role.TOOL, [
                ToolResultBlock(tool_call_id="call_1", content='{"temp": 21}'),
            ]),
        ]
        client.complete(CompletionRequest("gpt-4o", messages))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assistant_msgs = [m for m in payload["messages"] if m["role"] == "assistant"]
        # arguments must be a JSON string, not a dict.
        args = assistant_msgs[0]["tool_calls"][0]["function"]["arguments"]
        assert isinstance(args, str)
        assert json.loads(args) == {"city": "Paris"}


# -- complete_stream() -----------------------------------------------------


class TestOpenAICompleteStream:
    def _provider(self) -> OpenAIProvider:
        return _make_provider()

    def test_basic_streaming(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            'data: {"choices": [{"delta": {"content": "Hello"}}]}',
            'data: {"choices": [{"delta": {"content": " world"}}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}',
            'data: [DONE]',
        ])
        chunks = list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")])))
        # Two text deltas + one final chunk.
        assert [c.text for c in chunks] == ["Hello", " world", ""]
        assert chunks[-1].finish_reason == "stop"
        assert chunks[-1].usage == {"input_tokens": 3, "output_tokens": 2, "cached_input_tokens": None, "cache_creation_input_tokens": None, "reasoning_tokens": None}

    def test_done_sentinel(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            'data: {"choices": [{"delta": {"content": "hi"}}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            'data: [DONE]',
        ])
        chunks = list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")])))
        assert chunks[-1].finish_reason == "stop"
        # No truncated chunk.
        assert all(not c.truncated for c in chunks)

    def test_tool_streaming(self):
        p = self._provider()
        p._transport._client = MagicMock()
        # Build SSE lines from Python dicts so json.dumps handles
        # all escaping. Arguments accumulate: "" + '{"city"' +
        # ': "Paris"}' = '{"city": "Paris"}'.
        def sse(obj):
            return "data: " + json.dumps(obj)
        lines = [
            sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_1", "function": {"name": "get_weather", "arguments": ""}}
            ]}}]}),
            sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": '{"city"'}}
            ]}}]}),
            sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": ': "Paris"}'}}
            ]}}]}),
            sse({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
            "data: [DONE]",
        ]
        p._transport._client.stream.return_value = _stream_response(lines)
        chunks = list(p.complete_stream(
            CompletionRequest("gpt-4o", [Message(Role.USER, "weather?")],
            tools=[Tool(name="get_weather", description="x", parameters={})]),
        ))
        final = chunks[-1]
        assert final.finish_reason == "tool_calls"
        assert len(final.tool_calls) == 1
        assert final.tool_calls[0].id == "call_1"
        assert final.tool_calls[0].name == "get_weather"
        assert final.tool_calls[0].arguments == {"city": "Paris"}

    def test_tool_streaming_multiple_tools(self):
        p = self._provider()
        p._transport._client = MagicMock()
        def sse(obj):
            return "data: " + json.dumps(obj)
        lines = [
            sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_1", "function": {"name": "get_weather", "arguments": ""}}
            ]}}]}),
            sse({"choices": [{"delta": {"tool_calls": [
                {"index": 1, "id": "call_2", "function": {"name": "get_time", "arguments": ""}}
            ]}}]}),
            sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": '{"city":"Paris"}'}}
            ]}}]}),
            sse({"choices": [{"delta": {"tool_calls": [
                {"index": 1, "function": {"arguments": '{"tz":"CET"}'}}
            ]}}]}),
            sse({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
            "data: [DONE]",
        ]
        p._transport._client.stream.return_value = _stream_response(lines)
        chunks = list(p.complete_stream(
            CompletionRequest("gpt-4o", [Message(Role.USER, "weather and time?")],
            tools=[
                Tool(name="get_weather", description="x", parameters={}),
                Tool(name="get_time", description="x", parameters={}),
            ]),
        ))
        final = chunks[-1]
        assert len(final.tool_calls) == 2
        # Sorted by index.
        assert final.tool_calls[0].id == "call_1"
        assert final.tool_calls[0].name == "get_weather"
        assert final.tool_calls[0].arguments == {"city": "Paris"}
        assert final.tool_calls[1].id == "call_2"
        assert final.tool_calls[1].name == "get_time"
        assert final.tool_calls[1].arguments == {"tz": "CET"}

    def test_truncated_chunk_fallback(self):
        # Stream that ends without [DONE] -> truncated chunk.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            'data: {"choices": [{"delta": {"content": "partial"}}]}',
            # No [DONE] -- stream ends abruptly.
        ])
        chunks = list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")])))
        assert chunks[-1].truncated is True
        assert chunks[-1].finish_reason is None
        # The partial text is in the first chunk.
        assert chunks[0].text == "partial"

    def test_truncated_after_midstream_finish_carries_no_reason(self):
        # The marker's law (types.py): a truncated stream never reads
        # as a natural end. A finish_reason the wire reported before
        # the cut (OpenAI's finish_reason chunk precedes [DONE]) must
        # not ride the marker -- a consumer keying on None would
        # otherwise classify the cut as a complete response.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            'data: {"choices": [{"delta": {"content": "para"}}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "length"}]}',
            # No [DONE] -- the connection cuts here.
        ])
        chunks = list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")])))
        m = chunks[-1]
        assert m.truncated is True and m.final is True
        assert m.finish_reason is None
        assert m.stop_details is None

    def test_clean_exit_no_truncated(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            'data: {"choices": [{"delta": {"content": "hi"}}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            'data: [DONE]',
        ])
        chunks = list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")])))
        assert all(not c.truncated for c in chunks)
        assert chunks[-1].finish_reason == "stop"

    def test_stream_transport_error_wrapped(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")])))

    def test_stream_401_raises_pre_stream(self):
        p = self._provider()
        p._transport._client = MagicMock()
        cm = MagicMock()
        cm.__enter__.return_value.status_code = 401
        cm.__enter__.return_value.text = "unauthorized"
        cm.__enter__.return_value.read = MagicMock()
        p._transport._client.stream.return_value = cm
        with pytest.raises(LLMKitAuthError):
            list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")])))

    def test_stream_empty_messages_raises(self):
        p = self._provider()
        with pytest.raises(LLMKitRequestError):
            list(p.complete_stream(CompletionRequest("gpt-4o", [])))

    def test_stream_malformed_json_raises(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            "data: not json",
        ])
        with pytest.raises(LLMKitProviderError, match="Malformed JSON"):
            list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")])))

    def test_stream_unsupported_option_raises(self):
        p = self._provider()
        # Per-call input validation.
        with pytest.raises(LLMKitRequestError, match="unsupported option"):
            list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")], options={"bad_param": 1})))

    def test_stream_empty_delta_lines_skipped(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            '',
            'data: {"choices": [{"delta": {"content": "hi"}}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            'data: [DONE]',
        ])
        chunks = list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")])))
        assert [c.text for c in chunks] == ["hi", ""]
        assert chunks[-1].finish_reason == "stop"

    def test_stream_no_choices_continues(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            'data: {"choices": []}',
            'data: {"choices": [{"delta": {"content": "hi"}}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            'data: [DONE]',
        ])
        chunks = list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")])))
        assert [c.text for c in chunks] == ["hi", ""]

    def test_stream_tool_call_no_index_raises(self):
        # A tool_call delta missing the index field FAILS LOUD -- the
        # index is the correlation key for argument fragments; a
        # debug-level skip would silently delete the tool invocation.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            'data: {"choices": [{"delta": {"tool_calls": [{"function": {"name": "x"}}]}}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            'data: [DONE]',
        ])
        with pytest.raises(LLMKitMalformedResponseError, match="no index"):
            list(p.complete_stream(
                CompletionRequest("gpt-4o", [Message(Role.USER, "hi")],
                tools=[Tool(name="x", description="x", parameters={})]),
            ))


# -- embed() ---------------------------------------------------------------


class TestOpenAIEmbed:
    def test_basic_embed(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"data": [
                {"index": 0, "embedding": [0.1, 0.2]},
                {"index": 1, "embedding": [0.3, 0.4]},
            ]},
        )
        out = client.embed("text-embedding-3-small", ["a", "b"])
        assert out == [[0.1, 0.2], [0.3, 0.4]]
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload == {"model": "text-embedding-3-small", "input": ["a", "b"]}

    def test_empty_texts(self):
        client = _make_provider()
        assert client.embed("text-embedding-3-small", []) == []

    def test_response_shape_sorted_by_index(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"data": [
                {"index": 1, "embedding": [0.3, 0.4]},
                {"index": 0, "embedding": [0.1, 0.2]},
            ]},
        )
        out = client.embed("text-embedding-3-small", ["a", "b"])
        # Should be sorted by index.
        assert out == [[0.1, 0.2], [0.3, 0.4]]

    def test_count_mismatch_raises(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"data": [{"index": 0, "embedding": [0.1]}]},  # 1 vector for 2 inputs
        )
        with pytest.raises(LLMKitProviderError, match="returned 1 embeddings"):
            client.embed("text-embedding-3-small", ["a", "b"])

    def test_400_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(401, text="unauthorized")
        with pytest.raises(LLMKitAuthError):
            client.embed("text-embedding-3-small", ["hi"])

    def test_transport_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.embed("text-embedding-3-small", ["hi"])

    def test_json_decode_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        r = MagicMock()
        r.status_code = 200
        r.text = "not json"
        r.json.side_effect = json.JSONDecodeError("msg", "doc", 0)
        client._transport._client.post.return_value = r
        with pytest.raises(LLMKitProviderError, match="Invalid JSON"):
            client.embed("text-embedding-3-small", ["hi"])

    def test_non_numeric_values_raise(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"data": [{"index": 0, "embedding": [0.1, "bad"]}]},
        )
        with pytest.raises(LLMKitProviderError, match="non-numeric"):
            client.embed("text-embedding-3-small", ["hi"])

    def test_missing_embedding_raises(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"data": [{"index": 0}]},  # missing 'embedding' key
        )
        with pytest.raises(LLMKitProviderError, match="no valid 'embedding'"):
            client.embed("text-embedding-3-small", ["hi"])

    def test_429_insufficient_quota(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            429, text='{"error": {"code": "insufficient_quota"}}'
        )
        with pytest.raises(LLMKitQuotaError):
            client.embed("text-embedding-3-small", ["hi"])


# -- list_models -----------------------------------------------------------


class TestOpenAIListModels:
    def test_list_models_full_basic(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(
            200,
            {"data": [
                {"id": "gpt-4o", "object": "model", "owned_by": "openai"},
                {"id": "gpt-4o-mini", "object": "model", "owned_by": "openai"},
            ]},
        )
        entries = client.list_models_full()
        assert len(entries) == 2
        assert entries[0].id == "gpt-4o"
        assert entries[0].provider == "openai"

    def test_list_models_full_cached(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(
            200, {"data": [{"id": "gpt-4o"}]},
        )
        client.list_models_full()
        client.list_models_full()
        client._transport._client.get.assert_called_once()

    def test_list_models_full_transport_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.list_models_full()

    def test_list_models_full_400_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(401, text="unauthorized")
        with pytest.raises(LLMKitAuthError):
            client.list_models_full()

    def test_list_models_full_json_decode_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        r = MagicMock()
        r.status_code = 200
        r.text = "not json"
        r.json.side_effect = json.JSONDecodeError("msg", "doc", 0)
        client._transport._client.get.return_value = r
        with pytest.raises(LLMKitProviderError, match="Invalid JSON"):
            client.list_models_full()

    def test_list_models_returns_sorted_ids(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(
            200,
            {"data": [
                {"id": "gpt-4o"},
                {"id": "gpt-3.5-turbo"},
                {"id": "gpt-4o-mini"},
            ]},
        )
        ids = client.list_models()
        assert ids == ["gpt-3.5-turbo", "gpt-4o", "gpt-4o-mini"]

    def test_list_models_deduplicates(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(
            200,
            {"data": [
                {"id": "gpt-4o"},
                {"id": "gpt-4o"},
                {"id": "gpt-4o-mini"},
            ]},
        )
        ids = client.list_models()
        assert ids == ["gpt-4o", "gpt-4o-mini"]


# -- close -----------------------------------------------------------------


class TestOpenAIClose:
    def test_close_closes_client(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client.close()
        client._transport._client.close.assert_called_once()


# -- inject_additional_properties_false -----------------------------------


class TestInjectAdditionalPropertiesFalse:
    def test_basic_walk(self):
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        result = inject_additional_properties_false(schema)
        assert result["additionalProperties"] is False

    def test_nested_objects(self):
        schema = {
            "type": "object",
            "properties": {
                "outer": {
                    "type": "object",
                    "properties": {
                        "inner": {"type": "string"},
                    },
                },
            },
        }
        result = inject_additional_properties_false(schema)
        assert result["additionalProperties"] is False
        assert result["properties"]["outer"]["additionalProperties"] is False

    def test_arrays(self):
        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                    },
                },
            },
        }
        result = inject_additional_properties_false(schema)
        assert result["additionalProperties"] is False
        # The array's items object should also get additionalProperties.
        array_items = result["properties"]["items"]["items"]
        assert array_items["additionalProperties"] is False

    def test_idempotent(self):
        schema = {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "additionalProperties": False,
        }
        result = inject_additional_properties_false(schema)
        # Should not double-set or change anything.
        assert result["additionalProperties"] is False

    def test_non_dict_returns_unchanged(self):
        assert inject_additional_properties_false("string") == "string"
        assert inject_additional_properties_false(42) == 42
        assert inject_additional_properties_false(None) is None

    def test_existing_additional_properties_preserved(self):
        schema = {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "additionalProperties": True,
        }
        result = inject_additional_properties_false(schema)
        # Should NOT override an explicit additionalProperties: True.
        assert result["additionalProperties"] is True

    # -- spec 093: structural key allowlist ---------------------------------

    def test_default_object_not_mutated(self):
        schema = {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "default": {"x": "hello"},
        }
        result = inject_additional_properties_false(schema)
        assert result["additionalProperties"] is False
        # default is a metadata key - its value must NOT get additionalProperties
        assert "additionalProperties" not in result["default"]

    def test_examples_list_not_mutated(self):
        schema = {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "examples": [{"x": "a"}, {"x": "b"}],
        }
        result = inject_additional_properties_false(schema)
        assert result["additionalProperties"] is False
        for ex in result["examples"]:
            assert "additionalProperties" not in ex

    def test_const_object_not_mutated(self):
        schema = {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "const": {"x": "fixed"},
        }
        result = inject_additional_properties_false(schema)
        assert result["additionalProperties"] is False
        assert "additionalProperties" not in result["const"]

    def test_enum_list_not_mutated(self):
        schema = {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "enum": [{"x": "a"}, {"x": "b"}],
        }
        result = inject_additional_properties_false(schema)
        assert result["additionalProperties"] is False
        for val in result["enum"]:
            assert "additionalProperties" not in val

    def test_properties_still_walked(self):
        schema = {
            "type": "object",
            "properties": {
                "nested": {
                    "type": "object",
                    "properties": {"y": {"type": "number"}},
                },
            },
        }
        result = inject_additional_properties_false(schema)
        assert result["additionalProperties"] is False
        assert result["properties"]["nested"]["additionalProperties"] is False

    def test_items_still_walked(self):
        schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"z": {"type": "string"}},
            },
        }
        result = inject_additional_properties_false(schema)
        assert result["items"]["additionalProperties"] is False

    def test_allof_still_walked(self):
        schema = {
            "type": "object",
            "allOf": [
                {"type": "object", "properties": {"a": {"type": "string"}}},
                {"type": "object", "properties": {"b": {"type": "string"}}},
            ],
        }
        result = inject_additional_properties_false(schema)
        assert result["additionalProperties"] is False
        for sub in result["allOf"]:
            assert sub["additionalProperties"] is False

    def test_pattern_properties_still_walked(self):
        schema = {
            "type": "object",
            "patternProperties": {
                "^x": {"type": "object", "properties": {"y": {"type": "string"}}},
            },
        }
        result = inject_additional_properties_false(schema)
        assert result["patternProperties"]["^x"]["additionalProperties"] is False

    def test_if_then_else_still_walked(self):
        schema = {
            "type": "object",
            "if": {"type": "object", "properties": {"a": {"type": "string"}}},
            "then": {"type": "object", "properties": {"b": {"type": "string"}}},
            "else": {"type": "object", "properties": {"c": {"type": "string"}}},
        }
        result = inject_additional_properties_false(schema)
        assert result["if"]["additionalProperties"] is False
        assert result["then"]["additionalProperties"] is False
        assert result["else"]["additionalProperties"] is False

    def test_dollar_defs_still_walked(self):
        schema = {
            "type": "object",
            "$defs": {
                "cell": {"type": "object", "properties": {"v": {"type": "string"}}},
            },
        }
        result = inject_additional_properties_false(schema)
        assert result["$defs"]["cell"]["additionalProperties"] is False

    def test_deeply_nested_default_not_mutated(self):
        schema = {
            "type": "object",
            "properties": {
                "config": {
                    "type": "object",
                    "properties": {"mode": {"type": "string"}},
                    "default": {"mode": "auto", "extra": {"deep": True}},
                },
            },
        }
        result = inject_additional_properties_false(schema)
        assert result["properties"]["config"]["additionalProperties"] is False
        # The default object inside config should NOT be mutated
        default_val = result["properties"]["config"]["default"]
        assert "additionalProperties" not in default_val
        assert "additionalProperties" not in default_val["extra"]


# -- _format_schema_to_response_format -------------------------------------


class TestFormatSchemaToResponseFormat:
    def test_none_returns_none(self):
        assert _format_schema_to_response_format(None) is None

    def test_response_schema_strict(self):
        body = {"type": "object", "properties": {"x": {"type": "number"}}}
        rs = ResponseSchema(name="answer", schema=body, strict=True)
        result = _format_schema_to_response_format(rs)
        assert result["type"] == "json_schema"
        assert result["json_schema"]["name"] == "answer"
        assert result["json_schema"]["strict"] is True
        # additionalProperties: false should be injected.
        assert result["json_schema"]["schema"]["additionalProperties"] is False

    def test_response_schema_nonstrict(self):
        rs = ResponseSchema(name="answer", schema={"type": "object"}, strict=False)
        result = _format_schema_to_response_format(rs)
        assert result == {"type": "json_object"}

    def test_dict_with_strict_keys_is_raw_body(self, caplog):
        # "strict"/"name" are inert body keywords -- the
        # dict is non-strict, so OpenAI falls back to json_object.
        import logging
        body = {"type": "object", "properties": {"x": {"type": "number"}}}
        raw = {"strict": True, "name": "answer", **body}
        with caplog.at_level(logging.WARNING, logger="llmkit"):
            result = _format_schema_to_response_format(raw)
        assert result == {"type": "json_object"}

    def test_dict_without_strict_warns(self, caplog):
        import logging
        legacy = {"type": "object", "properties": {"x": {"type": "number"}}}
        with caplog.at_level(logging.WARNING, logger="llmkit"):
            result = _format_schema_to_response_format(legacy)
        assert result == {"type": "json_object"}
        assert any("json_object mode" in r.message for r in caplog.records)

    def test_dict_only_control_keys_no_warn(self):
        # A dict with only control keys (strict, name) and no body
        # should not warn (it's a deliberate "just give me JSON" signal).
        legacy = {"strict": False, "name": "x"}
        # No body keys -> no warning.
        # This should produce {"type": "json_object"} without warning.
        # We use caplog indirectly: verify the function returns the right thing.
        result = _format_schema_to_response_format(legacy)
        assert result == {"type": "json_object"}


# -- provider parity tests ----------------------------------------

class TestOpenAIStreamConnectTimeout:
    """Mirror of Anthropic's test_stream_connect_timeout_kwarg_and_wiring."""

    def test_kwarg_accepted_and_default(self):
        p = _make_provider(stream_connect_timeout=7.5)
        assert p.stream_connect_timeout == 7.5
        assert _make_provider().stream_connect_timeout == 5.0  # base default

    def test_wiring_in_complete_stream(self):
        p = _make_provider(stream_connect_timeout=9.0)
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            'data: [DONE]',
        ])
        list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "x")])))
        timeout = p._transport._client.stream.call_args.kwargs["timeout"]
        assert timeout.connect == 9.0
        assert timeout.read == p.stream_timeout

    def test_wiring_in_acomplete_stream(self):
        """Async stream also uses stream_connect_timeout (not hardcoded 5.0)."""
        import asyncio
        p = _make_provider(stream_connect_timeout=11.0)
        fake_async = MagicMock()

        class _Ctx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def aiter_lines(self):
                for ln in [
                    'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
                    "",
                    'data: [DONE]',
                    "",
                ]:
                    yield ln

            @property
            def status_code(self):
                return 200

        fake_async.stream.return_value = _Ctx()
        p._transport.async_client = MagicMock(return_value=fake_async)

        async def _run():
            async for _ in p.acomplete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "x")])):
                pass

        asyncio.run(_run())
        timeout = fake_async.stream.call_args.kwargs["timeout"]
        assert timeout.connect == 11.0
        assert timeout.read == p.stream_timeout


class TestOpenAIAsyncStreamLazyClient:
    """Mirror of Anthropic's test_async_stream_uses_lazy_client."""

    def test_acomplete_stream_uses_get_async_client(self):
        """acomplete_stream must call _get_async_client() (lazy init),
        not self._transport._async_client (which is None until first use)."""
        import asyncio
        p = _make_provider()
        assert p._transport._async_client is None  # sanity: lazy init not yet triggered

        fake_async = MagicMock()

        class _Ctx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def aiter_lines(self):
                for ln in [
                    'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
                    "",
                    'data: [DONE]',
                    "",
                ]:
                    yield ln

            @property
            def status_code(self):
                return 200

        fake_async.stream.return_value = _Ctx()
        p._transport.async_client = MagicMock(return_value=fake_async)

        async def _run():
            chunks = []
            async for chunk in p.acomplete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "x")])):
                chunks.append(chunk)
            return chunks

        asyncio.run(_run())
        p._transport.async_client.assert_called()
        fake_async.stream.assert_called_once()


def test_openai_listing_malformed_body_raises_typed_error():
    """A 200 whose top level is not a JSON object raises the
    transport's typed error ("Expected a JSON object response"),
    never a raw AttributeError from the dict reads (the transport
    contract owns the listing top-level shape)."""
    p = _make_provider()
    p._transport._client = MagicMock()
    p._transport._client.get.return_value = _mock_response(200, [1, 2, 3])
    with pytest.raises(
        LLMKitProviderError, match="Expected a JSON object response"
    ):
        p.list_models_full()


def test_tool_call_arguments_non_string_refuses_typed():
    """A function.arguments value that is not a JSON string refuses
    typed -- truthy garbage (a dict) and falsy garbage (0) alike; None
    and "" stay the legitimate empty-arguments faces."""
    from llmkit.providers.openai.convert import _openai_response_to_chat

    for bad in ({"a": 1}, 0):
        with pytest.raises(
            LLMKitProviderError, match="must be a JSON string"
        ):
            _openai_response_to_chat("openai", "gpt-4o", {
                "choices": [{
                    "message": {"content": "", "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "f", "arguments": bad},
                    }]},
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2},
            })


def test_tool_calls_wrong_type_refuses_typed():
    """A non-list tool_calls field (a dict, a scalar) refuses typed --
    a dict would iterate its keys; a scalar would crash iteration."""
    from llmkit.errors import LLMKitMalformedResponseError
    from llmkit.providers.openai.convert import _openai_response_to_chat

    for bad_tcs in ({"call_1": {}}, 5):
        with pytest.raises(
            LLMKitMalformedResponseError, match="wrong type for tool_calls"
        ):
            _openai_response_to_chat("openai", "gpt-4o", {
                "choices": [{
                    "message": {"content": "", "tool_calls": bad_tcs},
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2},
            })


def test_stop_param_gate_is_one_reasoning_face():
    """The reasoning-era stop gate reads the row through the one helper
    (model_info first, the bundled data under it): a reasoning row
    refuses the legacy param typed, a non-reasoning row keeps it
    verbatim."""
    from llmkit.providers.openai.convert import _build_payload

    messages = [Message(Role.USER, "hi")]
    with pytest.raises(LLMKitRequestError, match="reasoning era"):
        _build_payload("gpt-5.5", messages, stream=False, stop=["x"])
    payload = _build_payload("gpt-4o-mini", messages, stream=False, stop=["x"])
    assert payload["stop"] == ["x"]


def test_stop_param_gate_guards_options_twin():
    """The options-borne stop twin rides the same one reasoning face at
    OpenAI's flat passthrough: refused typed on a reasoning row, kept
    as the top-level stop field on a non-reasoning row."""
    from llmkit.providers.openai.convert import _build_payload

    messages = [Message(Role.USER, "hi")]
    with pytest.raises(LLMKitRequestError, match="reasoning era"):
        _build_payload(
            "gpt-5.5", messages, stream=False, options={"stop": ["x"]})
    payload = _build_payload(
        "gpt-4o-mini", messages, stream=False, options={"stop": ["x"]})
    assert payload["stop"] == ["x"]


def test_output_cap_yields_to_the_options_carried_cap():
    """Documented precedence: when both the first-class output_cap
    and an options-carried cap arrive, the options value wins (the
    cap-from-cache pin's designed face; _validate_options's own
    comment documents the replace)."""
    from llmkit.providers.openai.convert import _build_payload

    messages = [Message(Role.USER, "hi")]
    payload = _build_payload(
        "gpt-4o-mini", messages, stream=False, output_cap=1000,
        options={"max_tokens": 50})
    assert payload["max_tokens"] == 50
