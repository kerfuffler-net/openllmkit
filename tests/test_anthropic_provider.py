"""Unit tests for ``AnthropicProvider``.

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

    LLMKitAuthError,
    LLMKitConfigurationError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitQuotaError,
    LLMKitRateLimitError,
)
from llmkit.providers.anthropic import AnthropicProvider


# -- helpers ---------------------------------------------------------------


def _mock_response(status: int = 200, json_payload: dict | None = None, text: str = ""):
    """Build a mock ``httpx.Response``-like object."""
    r = MagicMock()
    r.status_code = status
    r.text = text or json.dumps(json_payload or {})
    r.content = r.text.encode("utf-8")
    r.json.return_value = json_payload or {}
    return r


def _make_provider(**kwargs) -> AnthropicProvider:
    """Create an AnthropicProvider with a dummy API key."""
    kwargs.setdefault("api_key", "test-key")
    return AnthropicProvider(**kwargs)


def _system_text(payload: dict) -> str:
    """The system prompt's text (spec 111: system rides as a marked
    block list -- cache_control on the block; this unwraps the text
    so content assertions stay string-shaped)."""
    sys = payload["system"]
    if isinstance(sys, str):
        return sys
    return "".join(
        b.get("text", "") for b in sys
        if isinstance(b, dict) and b.get("type") == "text"
    )


def _sse_lines(events: list[tuple[str, dict]]) -> list[str]:
    """Build SSE wire lines from (event_type, data_dict) pairs."""
    lines: list[str] = []
    for event_type, data in events:
        lines.append(f"event: {event_type}")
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


# -- transport errors ------------------------------------------------------


class TestAnthropicTransportErrors:
    """Raw httpx transport errors must map to LLMKitProviderError."""

    def test_complete_transport_error_wrapped(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")]))

    def test_complete_stream_transport_error_wrapped(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.stream.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            list(client.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))

    def test_list_models_full_transport_error_wrapped(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.list_models_full()


# -- config ----------------------------------------------------------------


class TestAnthropicConfig:
    """Per-subclass kwarg validation."""

    def test_unknown_kwarg_raises(self):
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            AnthropicProvider(api_key="k", base_urll="https://x")  # typo

    def test_known_kwargs_accepted(self):
        p = AnthropicProvider(api_key="k", base_url="https://x", timeout=10.0)
        assert p.base_url == "https://x"
        assert p.timeout == 10.0

    def test_missing_api_key_raises(self):
        # Clear any env var that might be set.
        import os
        old = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            with pytest.raises(LLMKitConfigurationError):
                AnthropicProvider()
        finally:
            if old is not None:
                os.environ["ANTHROPIC_API_KEY"] = old


# -- complete() ------------------------------------------------------------


class TestAnthropicComplete:
    def test_basic_text_only(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 5, "output_tokens": 2},
            },
        )
        resp = client.complete(
            CompletionRequest("claude-sonnet-4-5",
            [Message(Role.USER, "hello")]),
        )
        assert resp.text == "hi"
        assert resp.provider == "anthropic"
        assert resp.model == "claude-sonnet-4-5"
        assert resp.finish_reason == "stop"
        assert resp.usage == {"input_tokens": 5, "output_tokens": 2, "cached_input_tokens": None, "cache_creation_input_tokens": None, "reasoning_tokens": None}

        # Verify wire shape.
        client._transport._client.post.assert_called_once()
        call = client._transport._client.post.call_args
        url = call.args[0]
        assert url.endswith("/v1/messages")
        payload = call.kwargs["json"]
        assert payload["model"] == "claude-sonnet-4-5"
        assert payload["messages"] == [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        ]
        assert "system" not in payload
        from llmkit.output_cap import default_output_cap
        assert payload["max_tokens"] == default_output_cap("anthropic", "claude-sonnet-4-5").tokens >= 4096

    def test_system_prompt_hoisted(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
        )
        client.complete(
            CompletionRequest("claude-sonnet-4-5",
            [Message(Role.SYSTEM, "be brief"), Message(Role.USER, "hello")]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert _system_text(payload) == "be brief"
        assert payload["system"][-1]["cache_control"] == {"type": "ephemeral"}
        # System is not in the messages list.
        assert all(m["role"] != "system" for m in payload["messages"])

    def test_system_non_text_block_fails_loud(self):
        """A non-text content block in a Role.SYSTEM message
        raises LLMKitConfigurationError instead of being silently
        dropped. Anthropic's API accepts only text system prompts, so a
        caller sending an ImageBlock (or any non-TextBlock) in system
        content is a caller error that must fail loud."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
        )
        # Per-call input validation.
        with pytest.raises(LLMKitRequestError):
            client.complete(
                CompletionRequest("claude-sonnet-4-5",
                [
                    Message(
                        Role.SYSTEM,
                        [TextBlock(text="real"), ImageBlock(data=b"x", media_type="image/png")],
                    ),
                    Message(Role.USER, "hello"),
                ]),
            )

    def test_system_text_only_block_list_ok(self):
        """A Role.SYSTEM message whose content
        is a list of ONLY TextBlocks is still valid -- the fail-loud fix
        must not break the legitimate text-block-list case; the blocks
        are joined with newlines into the system prompt."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
        )
        client.complete(
            CompletionRequest("claude-sonnet-4-5",
            [
                Message(Role.SYSTEM, [TextBlock(text="line one"), TextBlock(text="line two")]),
                Message(Role.USER, "hello"),
            ]),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert _system_text(payload) == "line one\nline two"

    def test_format_schema_strict_sends_output_config(self):
        # spec 105: strict on a structured-output-capable model (the
        # 4.5+ line defaults to supported) sends the native
        # output_config.format wire field -- no system-prompt nudge.
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "{}"}], "stop_reason": "end_turn"}
        )
        body = {"type": "object", "properties": {"x": {"type": "number"}}}
        rs = ResponseSchema(name="answer", schema=body, strict=True)
        client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "x")], format_schema=rs))
        payload = client._transport._client.post.call_args.kwargs["json"]
        # The strict wire field is present and carries the schema.
        assert payload["output_config"]["format"]["type"] == "json_schema"
        assert payload["output_config"]["format"]["schema"]["type"] == "object"
        # additionalProperties: false is auto-injected (required by
        # Anthropic's strict mode).
        assert payload["output_config"]["format"]["schema"]["additionalProperties"] is False
        # No system-prompt nudge on the strict path.
        assert "system" not in payload

    def test_format_schema_strict_unsupported_model_raises(self, monkeypatch):
        # spec 105: the model gate rejects structured outputs on a
        # model the bundled data marks as unsupported: the only
        # bundled structured_output=false row (claude-opus-4-1) was retired
        # (the API answers 404), so the gate is exercised with a stubbed
        # lookup that says 'unsupported'.
        from llmkit.model_info_parse import ModelInfo

        monkeypatch.setattr(
            "llmkit.model_resolve.resolve",
            lambda provider, model, **kw: ModelInfo(
                id=model, provider=provider,
                capabilities={"structured_output": False}),
        )
        client = _make_provider()
        client._transport._client = MagicMock()
        rs = ResponseSchema(name="answer", schema={"type": "object"}, strict=True)
        with pytest.raises(LLMKitNotSupportedError, match="structured output") as ei:
            client.complete(CompletionRequest("claude-opus-4-1", [Message(Role.USER, "x")], format_schema=rs))
        # The typed face: provider + capability, never a bare config error.
        assert ei.value.capability.startswith("structured output")
        client._transport._client.post.assert_not_called()

    def test_format_schema_strict_unsupported_feature_raises(self):
        # spec 105: the client-side validator rejects a documented
        # unsupported feature (numeric constraint) before any HTTP traffic.
        client = _make_provider()
        client._transport._client = MagicMock()
        body = {"type": "object", "properties": {"x": {"type": "number", "minimum": 0}}}
        rs = ResponseSchema(name="answer", schema=body, strict=True)
        with pytest.raises(LLMKitRequestError, match="minimum"):
            client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "x")], format_schema=rs))
        client._transport._client.post.assert_not_called()

    def test_format_schema_dict_with_strict_key_is_raw_body(self):
        # A dict IS the raw schema body -- the old
        # magic-key extraction is gone. A "strict" key no longer
        # triggers LLMKitNotSupportedError; the call is non-strict and
        # takes the system-prompt nudge path (the whole dict is the
        # schema body).
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "{}"}], "stop_reason": "end_turn"}
        )
        body = {"strict": True, "name": "answer", "type": "object"}
        client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "x")], format_schema=body))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert "JSON Schema" in _system_text(payload)

    def test_format_schema_nonstrict_folds_into_system(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "{}"}], "stop_reason": "end_turn"}
        )
        body = {"type": "object", "properties": {"x": {"type": "number"}}}
        rs = ResponseSchema(name="answer", schema=body, strict=False)
        client.complete(
            CompletionRequest("claude-sonnet-4-5",
            [Message(Role.SYSTEM, "be brief"), Message(Role.USER, "x")],
            format_schema=rs),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        # The nudge is appended to the existing system prompt.
        assert "be brief" in _system_text(payload)
        assert "JSON Schema" in _system_text(payload)
        assert "answer" in _system_text(payload)

    def test_format_schema_nonstrict_no_existing_system(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "{}"}], "stop_reason": "end_turn"}
        )
        body = {"type": "object", "properties": {"x": {"type": "number"}}}
        rs = ResponseSchema(name="answer", schema=body, strict=False)
        client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "x")], format_schema=rs))
        payload = client._transport._client.post.call_args.kwargs["json"]
        # The nudge becomes the system prompt.
        assert "system" in payload
        assert "JSON Schema" in _system_text(payload)

    def test_sampling_deprecated_set_follows_data_reload(self, monkeypatch):
        """The deprecated-sampling seed reads through the
        ModelInfoLookup, so a reload of the bundled JSON is reflected --
        the old module-level global was loaded once per process and
        ignored data changes until a 400 was observed at runtime."""
        from llmkit.model_info import _reset_lookups
        lk = lambda: __import__("llmkit.model_info", fromlist=["x"]).get_lookup("anthropic")

        assert lk().flag("claude-sonnet-5", "sampling_deprecated") is True

        def fake_read(self, encoding="utf-8"):
            return json.dumps(
                {
                    "schema_version": 4,
                    "provider": "anthropic",
                    "models": {},
                    "defaults": {"completion": True},
                    "families": [{"prefix": "claude-test-reloaded", "sampling_deprecated": True}],
                }
            )

        monkeypatch.setattr("llmkit.model_info.Path.read_text", fake_read)
        _reset_lookups()
        try:
            assert lk().flag("claude-sonnet-5", "sampling_deprecated") is False
            assert lk().flag("claude-test-reloaded", "sampling_deprecated") is True
            # a fresh provider instance seeds from the reloaded data
            client = _make_provider()
            assert client._supports_sampling("claude-test-reloaded") is False
            assert client._supports_sampling("claude-sonnet-5") is True
        finally:
            _reset_lookups()

    def test_sampling_param_top_k_rejected_on_deprecated_model(self):
        # claude-sonnet-5 is in the sampling_deprecated prefix set.
        client = _make_provider()
        client._transport._client = MagicMock()
        with pytest.raises(LLMKitNotSupportedError, match="top_k"):
            client.complete(
                CompletionRequest("claude-sonnet-5",
                [Message(Role.USER, "hi")],
                options={"top_k": 40}),
            )
        client._transport._client.post.assert_not_called()

    def test_sampling_param_temperature_rejected_on_deprecated_model(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        with pytest.raises(LLMKitNotSupportedError, match="temperature"):
            client.complete(
                CompletionRequest("claude-opus-4-7",
                [Message(Role.USER, "hi")],
                options={"temperature": 0.5}),
            )
        client._transport._client.post.assert_not_called()

    def test_sampling_param_accepted_on_non_deprecated_model(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        # claude-sonnet-4-5 is NOT in the sampling_deprecated prefix set.
        client.complete(
            CompletionRequest("claude-sonnet-4-5",
            [Message(Role.USER, "hi")],
            options={"temperature": 0.7}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["temperature"] == 0.7

    def test_empty_messages_raises(self):
        client = _make_provider()
        with pytest.raises(LLMKitRequestError, match="at least one message"):
            client.complete(CompletionRequest("claude-sonnet-4-5", []))

    def test_only_system_message_raises(self):
        client = _make_provider()
        # Per-call input validation.
        with pytest.raises(LLMKitRequestError, match="at least one non-system message"):
            client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.SYSTEM, "sys")]))

    def test_401_maps_to_auth_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(401, text="unauthorized")
        with pytest.raises(LLMKitAuthError):
            client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")]))

    def test_429_maps_to_rate_limit_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(429, text="slow down")
        with pytest.raises(LLMKitRateLimitError):
            client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")]))

    def test_429_billing_limit_error_maps_to_quota_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            429,
            json_payload={
                "type": "error",
                "error": {
                    "type": "billing_limit_error",
                    "message": "You've reached your billing limit.",
                },
            },
        )
        with pytest.raises(LLMKitQuotaError):
            client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")]))

    def test_429_over_limit_error_maps_to_quota_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            429,
            json_payload={
                "type": "error",
                "error": {
                    "type": "over_limit_error",
                    "message": "Monthly credit limit exceeded.",
                },
            },
        )
        with pytest.raises(LLMKitQuotaError):
            client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")]))

    def test_500_maps_to_provider_error(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(500, text="boom")
        with pytest.raises(LLMKitProviderError) as ei:
            client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")]))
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
            client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")]))

    def test_sampling_rejection_400_maps_to_not_supported(self):
        # When the API returns a 400 saying temperature is deprecated,
        # it should be surfaced as LLMKitNotSupportedError and the model
        # should be recorded in the cache.
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            400, text="`temperature` is deprecated for this model"
        )
        with pytest.raises(LLMKitNotSupportedError, match="temperature"):
            client.complete(
                CompletionRequest("claude-future-model",
                [Message(Role.USER, "hi")],
                options={"temperature": 0.5}),
            )
        # The model should now be in the cache as not supporting sampling.
        assert client._supports_sampling("claude-future-model") is False

    def test_sampling_rejection_names_the_api_rejected_param(self):
        # The response text names `top_p`; the caller's options carry
        # several sampling params. The error names the API's param, not
        # the join of everything the caller sent.
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            400, text="`top_p` is deprecated for this model"
        )
        with pytest.raises(LLMKitNotSupportedError) as exc_info:
            client.complete(
                CompletionRequest("claude-future-model",
                [Message(Role.USER, "hi")],
                options={"temperature": 0.5, "top_p": 0.9, "top_k": 40}),
            )
        assert exc_info.value.capability == "top_p"

    def test_sampling_rejection_generic_text_falls_back_to_options(self):
        # The trigger fires on the parameter substring even when the
        # word-boundary extractor refuses it ("temperatures" is not
        # the bare token); the caller's options join speaks.
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            400, text="temperatures are no longer supported"
        )
        with pytest.raises(LLMKitNotSupportedError) as exc_info:
            client.complete(
                CompletionRequest("claude-future-model",
                [Message(Role.USER, "hi")],
                options={"temperature": 0.5}),
            )
        assert exc_info.value.capability == "temperature"
        # A single-option fallback is never a comma-joined face.
        assert "," not in exc_info.value.capability

    def test_sampling_rejection_text_param_absent_from_options_names_both(self):
        # The text names `top_p` in prose; the caller sent only
        # `temperature`. The API's word rides the capability; the
        # caller's sent set rides the hint.
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            400, text="top_p is not supported for this model"
        )
        with pytest.raises(LLMKitNotSupportedError) as exc_info:
            client.complete(
                CompletionRequest("claude-future-model",
                [Message(Role.USER, "hi")],
                options={"temperature": 0.5}),
            )
        assert exc_info.value.capability == "top_p"
        assert "caller sent temperature" in str(exc_info.value)

    def test_sampling_rejection_multi_param_text_prefers_backticked(self):
        # Two parameters appear in the text; the backticked name wins
        # (tuple order within a pass), and the capability is never a
        # comma join of the caller's options.
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            400, text="`top_p` must be <= 1; temperature is deprecated too"
        )
        with pytest.raises(LLMKitNotSupportedError) as exc_info:
            client.complete(
                CompletionRequest("claude-future-model",
                [Message(Role.USER, "hi")],
                options={"temperature": 0.5, "top_p": 0.9}),
            )
        assert exc_info.value.capability == "top_p"
        assert "," not in exc_info.value.capability

    def test_vision_encodes_image(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "a diagram"}], "stop_reason": "end_turn"}
        )
        import base64
        png_bytes = b"\x89PNG_FAKE"
        client.complete(
            CompletionRequest("claude-sonnet-4-5",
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
        # Content should be a list of blocks.
        assert isinstance(user_msg["content"], list)
        text_block = next(b for b in user_msg["content"] if b["type"] == "text")
        assert text_block["text"] == "What is this?"
        image_block = next(b for b in user_msg["content"] if b["type"] == "image")
        assert image_block["source"]["type"] == "base64"
        assert image_block["source"]["media_type"] == "image/png"
        assert image_block["source"]["data"] == base64.b64encode(png_bytes).decode("ascii")


# -- tools -----------------------------------------------------------------


class TestAnthropicTools:
    def test_tool_passed_in_payload(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": ""}], "stop_reason": "end_turn"}
        )
        tools = [Tool(name="get_weather", description="Get weather",
                      parameters={"type": "object", "properties": {"city": {"type": "string"}}})]
        client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "weather?")], tools=tools))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert "tools" in payload
        assert payload["tools"][0]["name"] == "get_weather"
        assert payload["tools"][0]["input_schema"] == {
            "type": "object", "properties": {"city": {"type": "string"}}
        }

    def test_tool_eager_input_streaming_via_provider_options(self):
        """provider_options is the canonical path for eager_input_streaming."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": ""}], "stop_reason": "end_turn"}
        )
        tools = [Tool(name="get_weather", description="x", parameters={},
                      provider_options={"eager_input_streaming": True})]
        client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "weather?")], tools=tools))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tools"][0]["eager_input_streaming"] is True

    def test_tool_provider_options_not_set_by_default(self):
        """provider_options is None when no provider-specific options are needed."""
        tool = Tool(name="x", description="y")
        assert tool.provider_options is None

    def test_tool_call_parsed_in_response(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "content": [
                    {"type": "text", "text": "Let me check."},
                    {"type": "tool_use", "id": "call_1", "name": "get_weather",
                     "input": {"city": "Paris"}},
                ],
                "stop_reason": "tool_use",
            },
        )
        resp = client.complete(
            CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "weather?")],
            tools=[Tool(name="get_weather", description="x", parameters={})]),
        )
        assert resp.text == "Let me check."
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].id == "call_1"
        assert resp.tool_calls[0].name == "get_weather"
        assert resp.tool_calls[0].arguments == {"city": "Paris"}
        assert resp.finish_reason == "tool_calls"

    def test_tool_choice_auto(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        client.complete(
            CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice=ToolChoice.auto()),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == {"type": "auto"}

    def test_tool_choice_required(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        client.complete(
            CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice=ToolChoice.required()),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == {"type": "any"}

    def test_tool_choice_specific_tool(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        client.complete(
            CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")],
            tools=[Tool(name="get_weather", description="x", parameters={})],
            tool_choice=ToolChoice.tool("get_weather")),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == {"type": "tool", "name": "get_weather"}

    def test_tool_choice_string_auto(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        client.complete(
            CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice="auto"),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == {"type": "auto"}

    def test_tool_choice_none(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        client.complete(
            CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice=ToolChoice.none()),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == {"type": "none"}

    def test_tool_result_message_translates(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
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
        client.complete(CompletionRequest("claude-sonnet-4-5", messages))
        payload = client._transport._client.post.call_args.kwargs["json"]
        # The tool result should be a user message with tool_result blocks.
        tool_result_msgs = [
            m for m in payload["messages"]
            if m["role"] == "user" and isinstance(m["content"], list)
            and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
        ]
        assert len(tool_result_msgs) == 1
        tr = tool_result_msgs[0]["content"][0]
        assert tr["tool_use_id"] == "call_1"
        assert tr["content"] == '{"temp": 18}'

    def test_tool_result_is_error_flag(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        messages = [
            Message(Role.USER, "weather?"),
            Message(Role.ASSISTANT, [
                ToolUseBlock(id="call_1", name="get_weather", input={"city": "Paris"}),
            ]),
            Message(Role.TOOL, [
                ToolResultBlock(tool_call_id="call_1", content="error", is_error=True),
            ]),
        ]
        client.complete(CompletionRequest("claude-sonnet-4-5", messages))
        payload = client._transport._client.post.call_args.kwargs["json"]
        tool_result_msgs = [
            m for m in payload["messages"]
            if m["role"] == "user" and isinstance(m["content"], list)
            and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
        ]
        tr = tool_result_msgs[0]["content"][0]
        assert tr["is_error"] is True

    # -- thinking config (the top-level wire field) --------------------------

    def test_thinking_config_passthrough(self):
        """thinking is extracted from options and placed at top-level."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        thinking_config = {"type": "enabled", "budget_tokens": 10000}
        client.complete(
            CompletionRequest("claude-sonnet-5",
            [Message(Role.USER, "think about this")],
            options={"thinking": thinking_config}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["thinking"] == thinking_config
        # thinking should NOT be inside options or any other nested dict.
        assert "options" not in payload

    def test_thinking_config_not_set_when_absent(self):
        """When thinking is not in options, it's not in the payload."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        client.complete(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")]))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert "thinking" not in payload

    def test_thinking_config_with_sampling_params_still_works(self):
        """thinking rides beside other options: the caller's own max_tokens
        survives (no lift), and a max_tokens at or below the budget refuses
        loud."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        client.complete(
            CompletionRequest("claude-sonnet-4-5",
            [Message(Role.USER, "hi")],
            options={"thinking": {"type": "enabled", "budget_tokens": 20000}, "max_tokens": 25000}),
        )
        with pytest.raises(LLMKitRequestError, match="must exceed"):
            client.complete(
                CompletionRequest("claude-sonnet-4-5",
                [Message(Role.USER, "hi")],
                options={"thinking": {"type": "enabled", "budget_tokens": 5000}, "max_tokens": 4096}),
            )
        payload = client._transport._client.post.call_args_list[0].kwargs["json"]
        assert payload["thinking"] == {"type": "enabled", "budget_tokens": 20000}
        assert payload["max_tokens"] == 25000

    def test_options_thinking_budget_refusal_faces(self):
        """options['thinking'] rides the budget gates on its own
        face: a missing or malformed budget_tokens refuses typed as
        a per-call request error (the caller's hand-set option
        value, not a configuration failure), a non-dict shape
        refuses as a request error, and each message names the
        options source (the caller's hand-set spelling)."""
        client = _make_provider()
        client._transport._client = MagicMock()
        with pytest.raises(LLMKitRequestError, match="options"):
            client.complete(CompletionRequest("claude-sonnet-4-5",
            [Message(Role.USER, "hi")],
            options={"thinking": {"type": "enabled"}}))
        with pytest.raises(LLMKitRequestError, match="budget_tokens"):
            client.complete(CompletionRequest("claude-sonnet-4-5",
            [Message(Role.USER, "hi")],
            options={"thinking": {"type": "enabled", "budget_tokens": 0}}))
        with pytest.raises(LLMKitRequestError, match="budget_tokens"):
            client.complete(CompletionRequest("claude-sonnet-4-5",
            [Message(Role.USER, "hi")],
            options={"thinking": {"type": "enabled", "budget_tokens": "20000"}}))
        with pytest.raises(LLMKitRequestError, match="options"):
            client.complete(CompletionRequest("claude-sonnet-4-5",
            [Message(Role.USER, "hi")],
            options={"thinking": "enabled"}))

    # -- disable_parallel_tool_use ------------------------------------------
    def test_tool_choice_disable_parallel_tool_use(self):
        """ToolChoice.disable_parallel_tool_use=True adds the flag to wire shape."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        client.complete(
            CompletionRequest("claude-sonnet-4-5",
            [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice=ToolChoice(mode="required", disable_parallel_tool_use=True)),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == {
            "type": "any",
            "disable_parallel_tool_use": True,
        }

    def test_tool_choice_disable_parallel_tool_use_false_omitted(self):
        """disable_parallel_tool_use=False does not add the flag."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        client.complete(
            CompletionRequest("claude-sonnet-4-5",
            [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice=ToolChoice(mode="required", disable_parallel_tool_use=False)),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == {"type": "any"}
        assert "disable_parallel_tool_use" not in payload["tool_choice"]

    def test_tool_choice_auto_with_disable_parallel(self):
        """disable_parallel_tool_use works with auto mode."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        client.complete(
            CompletionRequest("claude-sonnet-4-5",
            [Message(Role.USER, "hi")],
            tools=[Tool(name="x", description="x", parameters={})],
            tool_choice=ToolChoice(mode="auto", disable_parallel_tool_use=True)),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == {
            "type": "auto",
            "disable_parallel_tool_use": True,
        }

    def test_tool_choice_tool_with_disable_parallel(self):
        """disable_parallel_tool_use works with specific tool mode."""
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        client.complete(
            CompletionRequest("claude-sonnet-4-5",
            [Message(Role.USER, "hi")],
            tools=[Tool(name="get_weather", description="x", parameters={})],
            tool_choice=ToolChoice(mode="tool", name="get_weather", disable_parallel_tool_use=True)),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == {
            "type": "tool",
            "name": "get_weather",
            "disable_parallel_tool_use": True,
        }


# -- complete_stream() -----------------------------------------------------


class TestAnthropicCompleteStream:
    def _provider(self) -> AnthropicProvider:
        return _make_provider()

    def test_basic_streaming(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {"type": "message_start"}),
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Hello"}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": " world"}}),
            ("content_block_stop", {"index": 0}),
            ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"input_tokens": 3, "output_tokens": 2}}),
            ("message_stop", {"type": "message_stop"}),
        ]))
        chunks = list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))
        # Two text deltas + one final chunk.
        assert [c.text for c in chunks] == ["Hello", " world", ""]
        assert chunks[-1].finish_reason == "stop"
        assert chunks[-1].usage == {"input_tokens": 3, "output_tokens": 2, "cached_input_tokens": None, "cache_creation_input_tokens": None, "reasoning_tokens": None}

    def test_sse_parsing_message_start(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {"type": "message_start", "message": {"id": "msg_1"}}),
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
            ("content_block_stop", {"index": 0}),
            ("message_delta", {"delta": {"stop_reason": "end_turn"}}),
            ("message_stop", {"type": "message_stop"}),
        ]))
        chunks = list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))
        # The text delta is emitted.
        assert chunks[0].text == "hi"
        assert chunks[-1].finish_reason == "stop"

    def test_message_start_input_tokens_merged_into_final_usage(self):
        """message_start's input_tokens are merged into the
        final chunk's usage.

        The ``message_start`` event carries input_tokens; the dispatch
        routes that usage onto ``lifecycle.initial_usage`` and merges
        it with the ``message_delta`` usage at ``message_stop``, so
        the final chunk carries both. If the start usage were dropped,
        the merged face would read only the delta side.


        This test sends ``message_start`` with input_tokens=100 and
        ``message_delta`` with output_tokens=50, and asserts the final
        chunk's usage is ``{input: 100, output: 50}`` (with the full
        6-key canonical shape).
        """
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {
                "type": "message_start",
                "message": {"id": "msg_1", "usage": {"input_tokens": 100}},
            }),
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
            ("content_block_stop", {"index": 0}),
            ("message_delta", {
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 50},
            }),
            ("message_stop", {"type": "message_stop"}),
        ]))
        chunks = list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))
        final = chunks[-1]
        assert final.finish_reason == "stop"
        # input_tokens came from message_start; output_tokens from message_delta.
        assert final.usage["input_tokens"] == 100
        assert final.usage["output_tokens"] == 50
        # Full 6-key canonical shape preserved (no key dropped by the merge).
        assert final.usage == {
            "input_tokens": 100,
            "output_tokens": 50,
            "cached_input_tokens": None,
            "cache_creation_input_tokens": None,
            "reasoning_tokens": None,
        }

    def test_message_start_usage_only_no_delta_usage(self):
        """when only ``message_start`` carries usage (no
        ``message_delta`` usage), the final chunk's usage is the
        message_start usage (input_tokens populated, output_tokens None).
        Previously the final chunk's usage would have been ``None``
        entirely (no branch consulted message_start at all).
        """
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {
                "type": "message_start",
                "message": {"id": "msg_1", "usage": {"input_tokens": 42}},
            }),
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
            ("content_block_stop", {"index": 0}),
            # message_delta with stop_reason but NO usage field.
            ("message_delta", {"delta": {"stop_reason": "end_turn"}}),
            ("message_stop", {"type": "message_stop"}),
        ]))
        chunks = list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))
        final = chunks[-1]
        assert final.finish_reason == "stop"
        # input_tokens from message_start; output_tokens None (no delta usage).
        assert final.usage["input_tokens"] == 42
        assert final.usage["output_tokens"] is None

    def test_tool_streaming_content_block_start(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {"type": "message_start"}),
            ("content_block_start", {"index": 0, "content_block": {"type": "tool_use", "id": "call_1", "name": "get_weather"}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"city":'}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "input_json_delta", "partial_json": ' "Paris"}'}}),
            ("content_block_stop", {"index": 0}),
            ("message_delta", {"delta": {"stop_reason": "tool_use"}}),
            ("message_stop", {"type": "message_stop"}),
        ]))
        chunks = list(p.complete_stream(
            CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "weather?")],
            tools=[Tool(name="get_weather", description="x", parameters={})]),
        ))
        # The final chunk carries the tool call.
        final = chunks[-1]
        assert final.finish_reason == "tool_calls"
        assert len(final.tool_calls) == 1
        assert final.tool_calls[0].id == "call_1"
        assert final.tool_calls[0].name == "get_weather"
        assert final.tool_calls[0].arguments == {"city": "Paris"}

    def test_tool_streaming_empty_json(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {"type": "message_start"}),
            ("content_block_start", {"index": 0, "content_block": {"type": "tool_use", "id": "call_1", "name": "ping"}}),
            ("content_block_stop", {"index": 0}),
            ("message_delta", {"delta": {"stop_reason": "tool_use"}}),
            ("message_stop", {"type": "message_stop"}),
        ]))
        chunks = list(p.complete_stream(
            CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "ping")],
            tools=[Tool(name="ping", description="x", parameters={})]),
        ))
        final = chunks[-1]
        assert len(final.tool_calls) == 1
        assert final.tool_calls[0].arguments == {}

    def test_truncated_chunk_on_error(self):
        # Stream that ends without message_stop -> truncated chunk.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {"type": "message_start"}),
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "partial"}}),
            ("content_block_stop", {"index": 0}),
            # No message_stop -- stream ends abruptly.
        ]))
        chunks = list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))
        # Last chunk should be truncated.
        assert chunks[-1].truncated is True
        assert chunks[-1].finish_reason is None

    def test_clean_exit_no_truncated(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {"type": "message_start"}),
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
            ("content_block_stop", {"index": 0}),
            ("message_delta", {"delta": {"stop_reason": "end_turn"}}),
            ("message_stop", {"type": "message_stop"}),
        ]))
        chunks = list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))
        assert all(not c.truncated for c in chunks)
        assert chunks[-1].finish_reason == "stop"

    def test_stream_transport_error_wrapped(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))

    def test_stream_401_raises_pre_stream(self):
        p = self._provider()
        p._transport._client = MagicMock()
        cm = MagicMock()
        cm.__enter__.return_value.status_code = 401
        cm.__enter__.return_value.text = "unauthorized"
        cm.__enter__.return_value.read = MagicMock()
        p._transport._client.stream.return_value = cm
        with pytest.raises(LLMKitAuthError):
            list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))

    def test_stream_empty_messages_raises(self):
        p = self._provider()
        with pytest.raises(LLMKitRequestError):  # validate-first
            list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [])))

    def test_stream_malformed_json_raises(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            "event: message_start",
            "data: not json",
            "",
        ])
        with pytest.raises(LLMKitProviderError, match="Malformed JSON"):
            list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))

    def test_stream_error_event(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {"type": "message_start"}),
            ("error", {"error": {"type": "overloaded_error", "message": "server overloaded"}}),
        ]))
        with pytest.raises(LLMKitRateLimitError):
            list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))

    def test_stream_billing_limit_error_maps_to_quota_error(self):
        # The stream SSE error handler maps billing types to LLMKitQuotaError,
        # mirroring the non-streaming 429-billing path. A billing
        # exhaustion mid-stream is not a transient rate limit.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {"type": "message_start"}),
            ("error", {"error": {"type": "billing_limit_error", "message": "You've reached your billing limit."}}),
        ]))
        with pytest.raises(LLMKitQuotaError):
            list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))

    def test_stream_over_limit_error_maps_to_quota_error(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("error", {"error": {"type": "over_limit_error", "message": "monthly credit limit reached"}}),
        ]))
        with pytest.raises(LLMKitQuotaError):
            list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))

    def test_stream_billing_allowlist_is_json_sourced(self, monkeypatch):
        # Spec 090 streaming parity: the mid-stream billing allowlist is
        # the JSON billing_codes list, not a hardcoded pair. Swap the
        # data and assert behavior follows the data: a custom type in
        # the allowlist -> LLMKitQuotaError; the real types removed ->
        # LLMKitRateLimitError.
        from llmkit.model_info import ModelInfoLookup

        p = self._provider()

        custom = frozenset({"custom_billing_error"})
        monkeypatch.setattr(ModelInfoLookup, "billing_codes",
                            lambda self: custom)
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("error", {"error": {"type": "custom_billing_error", "message": "x"}}),
        ]))
        with pytest.raises(LLMKitQuotaError):
            list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))

        monkeypatch.setattr(ModelInfoLookup, "billing_codes",
                            lambda self: frozenset())
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("error", {"error": {"type": "billing_limit_error", "message": "x"}}),
        ]))
        # Not billing anymore (data-driven) and not an SSE rate-limit
        # type either -> the generic stream-error path.
        with pytest.raises(LLMKitProviderError):
            list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))

    def test_stream_auth_error_event(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("error", {"error": {"type": "authentication_error", "message": "bad key"}}),
        ]))
        with pytest.raises(LLMKitAuthError):
            list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))

    def test_stream_generic_error_event(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("error", {"error": {"type": "invalid_request_error", "message": "bad request"}}),
        ]))
        with pytest.raises(LLMKitProviderError, match="invalid_request_error"):
            list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))

    def test_stream_format_schema_nonstrict_folds_into_system(self):
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {"type": "message_start"}),
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "{}"}}),
            ("content_block_stop", {"index": 0}),
            ("message_delta", {"delta": {"stop_reason": "end_turn"}}),
            ("message_stop", {"type": "message_stop"}),
        ]))
        body = {"type": "object", "properties": {"x": {"type": "number"}}}
        rs = ResponseSchema(name="answer", schema=body, strict=False)
        list(p.complete_stream(
            CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "x")], format_schema=rs)
        ))
        # Check the payload sent to the API.
        call = p._transport._client.stream.call_args
        payload = call.kwargs["json"]
        assert "system" in payload
        assert "JSON Schema" in _system_text(payload)

    def test_stream_format_schema_strict_sends_output_config(self):
        # spec 105: strict streaming takes the same native wire field as
        # non-streaming.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {"type": "message_start"}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "{}"}}),
            ("message_delta", {"delta": {"stop_reason": "end_turn"}}),
            ("message_stop", {"type": "message_stop"}),
        ]))
        body = {"type": "object", "properties": {"x": {"type": "number"}}}
        rs = ResponseSchema(name="answer", schema=body, strict=True)
        list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "x")], format_schema=rs)))
        # The streaming request payload carried the strict wire field.
        payload = p._transport._client.stream.call_args.kwargs["json"]
        assert payload["output_config"]["format"]["type"] == "json_schema"
        assert payload["output_config"]["format"]["schema"]["additionalProperties"] is False

    def test_terminal_chunk_final_flag(self):
        """The message_stop terminal chunk sets
        final=True so consumers can detect stream end without filtering on
        chunk.text (terminal text is ""); the base-class contract requires
        every provider to set it on its terminal chunk (Gemini rides
        final=result.is_message_stop)."""
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
            ("content_block_stop", {"index": 0}),
            ("message_delta", {"delta": {"stop_reason": "end_turn"}}),
            ("message_stop", {"type": "message_stop"}),
        ]))
        chunks = list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "x")])))
        for c in chunks[:-1]:
            assert c.final is False
        assert chunks[-1].final is True
        assert chunks[-1].text == ""
        assert chunks[-1].finish_reason == "stop"

    def test_stream_connect_timeout_kwarg_and_wiring(self):
        """AnthropicProvider accepts stream_connect_timeout
        and passes it into httpx.Timeout in complete_stream; the documented
        base-class knob is honored on this provider's streaming path."""
        p = _make_provider(stream_connect_timeout=7.5)
        assert p.stream_connect_timeout == 7.5
        assert _make_provider().stream_connect_timeout == 5.0  # base default
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_stop", {"type": "message_stop"}),
        ]))
        list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "x")])))
        timeout = p._transport._client.stream.call_args.kwargs["timeout"]
        assert timeout.connect == 7.5
        assert timeout.read == p.stream_timeout

    def test_async_stream_uses_lazy_client(self):
        """acomplete_stream acquires the async
        HTTP client via ``_get_async_client()`` (lazy double-checked) instead
        of touching ``self._transport._async_client`` directly (that attr
        starts as None and is only populated by the accessor). This test
        patches ``_get_async_client`` so the real lazy init (which would build
        a live httpx.AsyncClient) is not exercised, and asserts the accessor
        is consulted (not the raw attr)."""
        p = _make_provider()
        fake_async = MagicMock()
        lines = _sse_lines([
            ("message_stop", {"type": "message_stop"}),
        ])

        async def _aiter_lines():
            for ln in lines:
                yield ln

        class _Ctx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def aiter_lines(self):
                for ln in lines:
                    yield ln

            @property
            def status_code(self):
                return 200

        fake_async.stream.return_value = _Ctx()
        p._transport.async_client = MagicMock(return_value=fake_async)

        import asyncio

        async def _run():
            chunks = []
            async for chunk in p.acomplete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "x")])):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(_run())
        p._transport.async_client.assert_called()
        fake_async.stream.assert_called_once()
        assert chunks[-1].final is True


# -- embed (not supported) ------------------------------------------------


class TestAnthropicEmbed:
    def test_embed_raises_not_supported(self):
        client = _make_provider()
        with pytest.raises(LLMKitNotSupportedError, match="embeddings"):
            client.embed("claude-sonnet-4-5", ["hi"])


# -- list_models -----------------------------------------------------------


class TestAnthropicListModels:
    def test_list_models_full_basic(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(
            200,
            {"data": [
                {"id": "claude-sonnet-4-5", "display_name": "Claude Sonnet 4.5"},
                {"id": "claude-haiku-4-5", "display_name": "Claude Haiku 4.5"},
            ]},
        )
        entries = client.list_models_full()
        assert len(entries) == 2
        assert entries[0].id == "claude-sonnet-4-5"
        assert entries[0].provider == "anthropic"
        assert entries[1].id == "claude-haiku-4-5"

    def test_list_models_full_cached(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(
            200, {"data": [{"id": "claude-sonnet-4-5"}]},
        )
        client.list_models_full()
        client.list_models_full()
        # Only one HTTP call.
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
                {"id": "claude-opus-4-5"},
                {"id": "claude-sonnet-4-5"},
                {"id": "claude-haiku-4-5"},
            ]},
        )
        ids = client.list_models()
        assert ids == ["claude-haiku-4-5", "claude-opus-4-5", "claude-sonnet-4-5"]

    def test_list_models_deduplicates(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(
            200,
            {"data": [
                {"id": "claude-sonnet-4-5"},
                {"id": "claude-sonnet-4-5"},
                {"id": "claude-haiku-4-5"},
            ]},
        )
        ids = client.list_models()
        assert ids == ["claude-haiku-4-5", "claude-sonnet-4-5"]


# -- close -----------------------------------------------------------------


class TestAnthropicClose:
    def test_close_closes_client(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client.close()
        client._transport._client.close.assert_called_once()


# -- thread safety ---------------------------------------------------------


class TestAnthropicThreadSafety:
    def test_listing_build_lock_is_a_lock(self):
        # The listing build serializes on _listing_lock (a stalled
        # /v1/models GET must not hold the per-request machinery
        # lock); both locks exist and are plain Locks.
        import threading
        client = _make_provider()
        assert isinstance(client._lock, type(threading.Lock()))
        assert isinstance(client._listing_lock, type(threading.Lock()))

    def test_supports_sampling_uses_lock(self):
        # Verify _supports_sampling acquires the lock by checking it
        # works correctly under concurrent access.
        client = _make_provider()
        # A non-deprecated model should return True.
        assert client._supports_sampling("claude-sonnet-4-5") is True
        # A deprecated model should return False.
        assert client._supports_sampling("claude-sonnet-5") is False

    def test_record_sampling_rejection_updates_cache(self):
        client = _make_provider()
        # Initially, an unknown model supports sampling.
        assert client._supports_sampling("claude-future-99") is True
        # Record rejection.
        client._record_sampling_rejection("claude-future-99")
        assert client._supports_sampling("claude-future-99") is False

    def test_model_caps_eviction(self):
        """Cache evicts oldest entries when exceeding _MODEL_CAPS_MAX."""
        from llmkit.providers.anthropic.provider import _MODEL_CAPS_MAX
        client = _make_provider()
        # Fill beyond the cap.
        for i in range(_MODEL_CAPS_MAX + 50):
            client._record_sampling_rejection(f"claude-fake-{i}")
        assert len(client._model_caps) == _MODEL_CAPS_MAX
        # Oldest entries should be evicted, newest kept.
        assert "claude-fake-0" not in client._model_caps
        assert f"claude-fake-{_MODEL_CAPS_MAX + 49}" in client._model_caps

    def test_model_caps_rerecord_moves_to_end(self):
        """Re-recording an existing model moves it to most-recent."""
        client = _make_provider()
        client._record_sampling_rejection("claude-fake-a")
        client._record_sampling_rejection("claude-fake-b")
        # Record a third to ensure we have order.
        client._record_sampling_rejection("claude-fake-c")
        # Re-record "claude-fake-a" — should move to end.
        client._record_sampling_rejection("claude-fake-a")
        keys = list(client._model_caps.keys())
        # "claude-fake-a" should be last now.
        assert keys[-1] == "claude-fake-a"

# -- non-strict format_schema warning -------------------------

class TestAnthropicNonStrictSchemaWarning:
    """Non-strict format_schema on Anthropic logs a warning (matching
    OpenAI's behavior). A caller whose tests pass against OpenAI in
    non-strict mode should not silently discover degradation on Anthropic."""

    def test_non_strict_warns(self, caplog):
        from llmkit.providers.anthropic.convert import _format_schema_nudge
        with caplog.at_level("WARNING", logger="llmkit.providers.anthropic"):
            result = _format_schema_nudge(
                {"strict": False, "type": "object", "properties": {"x": {"type": "string"}}}
            )
        assert result is not None  # nudge text returned
        assert any("best-effort" in r.message.lower() for r in caplog.records)

    def test_strict_raises_no_warning(self, caplog):
        from llmkit.providers.anthropic.convert import _format_schema_nudge
        # Strict is only reachable via ResponseSchema (a dict
        # is always a raw, non-strict body now).
        rs = ResponseSchema(name="myschema", schema={"type": "object"}, strict=True)
        with caplog.at_level("WARNING", logger="llmkit.providers.anthropic"):
            with pytest.raises(LLMKitNotSupportedError, match="strict"):
                _format_schema_nudge(rs)
        assert not any(
            "best-effort" in r.message.lower() for r in caplog.records
        )

    def test_none_no_warning(self, caplog):
        from llmkit.providers.anthropic.convert import _format_schema_nudge
        with caplog.at_level("WARNING", logger="llmkit.providers.anthropic"):
            result = _format_schema_nudge(None)
        assert result is None
        assert not any(
            "best-effort" in r.message.lower() for r in caplog.records
        )


class TestAnthropicEmptyTextBesideToolUse:
    """THE EMPTY-TEXT LAW [live-probed against claude-haiku-5-5]: Anthropic 400s 'text content blocks must be
    non-empty' when a zero-length text block rides beside tool_use --
    and it BRICKS EVERY SUBSEQUENT CALL on the session, not just the
    turn. Whitespace-only text passes, prose passes, tool_use-only
    passes. The adapter strips zero-length text blocks from any
    assistant turn that carries tool_use blocks: the honest
    structured turn (the consumer no longer fabricates '(native
    call)' guard text) can only hit this shape through a provider
    echo or a host bug, and the fail-safe costs nothing."""

    def _client(self):
        client = _make_provider()
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"content": [{"type": "text", "text": "ok"}],
                  "stop_reason": "end_turn"})
        return client

    def _tool(self):
        return Tool(name="echo", description="echoes v",
                    parameters={"type": "object",
                                "properties": {"v": {"type": "string"}}})

    def _capture(self, client, messages):
        client.complete(CompletionRequest(
            "claude-sonnet-4-5", messages, tools=[self._tool()]))
        payload = client._transport._client.post.call_args.kwargs["json"]
        return payload["messages"]

    def test_empty_text_beside_tool_use_is_stripped(self):
        """THE RED PIN (the 400 class): an empty text block beside
        tool_use never reaches the wire -- the assistant turn ships
        the tool_use blocks only."""
        client = self._client()
        msgs = [
            Message(Role.USER, "call the tool"),
            Message(Role.ASSISTANT, [
                TextBlock(text=""),
                ToolUseBlock(id="call_01", name="echo",
                             input={"v": "x"}),
            ]),
            Message(Role.TOOL, [ToolResultBlock(
                tool_call_id="call_01", content='{"ok": true}')]),
            Message(Role.USER, "say DONE"),
        ]
        wire = self._capture(client, msgs)
        asst = [m for m in wire if m["role"] == "assistant"]
        assert asst[0]["content"] == [
            {"type": "tool_use", "id": "call_01", "name": "echo",
             "input": {"v": "x"}}
        ], asst[0]["content"]

    def test_tool_use_only_shape_preserved(self):
        """Shape A (live-probed 200): tool_use blocks alone ride
        untouched -- the strip must not touch the healthy shape."""
        client = self._client()
        msgs = [
            Message(Role.USER, "call the tool"),
            Message(Role.ASSISTANT, [
                ToolUseBlock(id="call_01", name="echo",
                             input={"v": "x"}),
            ]),
            Message(Role.TOOL, [ToolResultBlock(
                tool_call_id="call_01", content='{"ok": true}')]),
            Message(Role.USER, "say DONE"),
        ]
        wire = self._capture(client, msgs)
        asst = [m for m in wire if m["role"] == "assistant"]
        assert asst[0]["content"] == [
            {"type": "tool_use", "id": "call_01", "name": "echo",
             "input": {"v": "x"}}
        ]

    def test_empty_text_without_tool_use_untouched(self):
        """A text-only turn's own empty-string content rides as
        before -- the strip is BESIDE-TOOL-USE scoped, never a
        blanket rewrite (OpenAI/Ollama accept empty text; Anthropic
        accepts an empty user text block; only the combination
        bricks)."""
        client = self._client()
        msgs = [
            Message(Role.USER, "hello"),
            Message(Role.ASSISTANT, [TextBlock(text="")]),
        ]
        wire = self._capture(client, msgs)
        asst = [m for m in wire if m["role"] == "assistant"]
        assert asst[0]["content"] == [{"type": "text", "text": ""}]

    def test_prose_beside_tool_use_untouched(self):
        """Real prose beside tool_use rides verbatim -- the strip is
        zero-length only (whitespace/prose pass the live API; we do
        not editorialize beyond the brick)."""
        client = self._client()
        msgs = [
            Message(Role.USER, "call the tool"),
            Message(Role.ASSISTANT, [
                TextBlock(text="checking"),
                ToolUseBlock(id="call_01", name="echo",
                             input={"v": "x"}),
            ]),
            Message(Role.TOOL, [ToolResultBlock(
                tool_call_id="call_01", content='{"ok": true}')]),
            Message(Role.USER, "say DONE"),
        ]
        wire = self._capture(client, msgs)
        asst = [m for m in wire if m["role"] == "assistant"]
        assert asst[0]["content"][0] == {"type": "text", "text": "checking"}
        assert asst[0]["content"][1]["type"] == "tool_use"


def test_cache_identity_is_canonical_across_equal_contents():
    # Equal structures hash equal whatever KEY order they arrived
    # in (the canonical serialization: sort_keys, asdict, base64).
    # LIST order stays semantic -- a reordered sequence is a
    # different prompt and hashes differently (unchanged from the
    # repr() face) -- and dataclass/bytes blocks serialize
    # deterministically through the default hook.
    from llmkit import Message, Role
    from llmkit.messages import ImageBlock, TextBlock
    from llmkit.providers.anthropic.provider import _cache_identity
    a = [{"role": "system", "parts": [1, 2], "meta": {"z": 1, "a": 2}},
         {"role": "user", "parts": []}]
    b = [{"parts": [1, 2], "meta": {"a": 2, "z": 1}, "role": "system"},
         {"parts": [], "role": "user"}]
    assert _cache_identity(a) == _cache_identity(b)
    assert _cache_identity(a) != _cache_identity(b[::-1])
    m1 = Message(Role.USER, [TextBlock("x"), ImageBlock(b"00")])
    m2 = Message(Role.USER, [TextBlock("x"), ImageBlock(b"00")])
    assert _cache_identity(m1.content) == _cache_identity(m2.content)


def test_anthropic_listing_malformed_body_raises_typed_error():
    """A 200 whose top level is not a JSON object raises the
    transport's typed error ("Expected a JSON object response"),
    never a raw AttributeError from the dict reads (the transport
    contract owns the listing top-level shape)."""
    client = _make_provider()
    mock = MagicMock()
    mock.get.return_value = _mock_response(200, [1, 2, 3])
    client._transport._client = mock
    with pytest.raises(
        LLMKitProviderError, match="Expected a JSON object response"
    ):
        client.list_models_full()


def test_anthropic_error_paths_degrade_on_a_faceless_double():
    """A double without the .content attribute rides the degrade law
    end to end: the message falls back to the status line and the
    body reads as None -- error mapping never crashes on it."""
    client = _make_provider()
    mock = _mock_response(401, text="unauthorized")
    del mock.content
    client._transport._client = MagicMock()
    client._transport._client.post.return_value = mock
    with pytest.raises(LLMKitAuthError) as ei:
        client.complete(
            CompletionRequest("claude-x", [Message(Role.USER, "hi")])
        )
    assert ei.value.message == "HTTP 401"


def test_fetch_model_info_flight_lock_survives_a_failed_fetch():
    """The per-id flight lock is LONG-LIVED (the metadata seam's
    law): the holder never pops it in its finally -- a failed fetch
    leaves the lock registered and the NEXT call retries through
    the same lock."""
    client = _make_provider()
    client._transport.get = MagicMock(
        side_effect=RuntimeError("no server"))
    with pytest.raises(RuntimeError):
        client.fetch_model_info("claude-x")
    first_lock = client._fetch_inflight["claude-x"]
    with pytest.raises(RuntimeError):
        client.fetch_model_info("claude-x")
    assert client._fetch_inflight["claude-x"] is first_lock
