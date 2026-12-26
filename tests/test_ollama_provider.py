"""Unit tests for ``OllamaProvider``.

We mock ``httpx.Client.post`` to assert the wire payload, then assert
the parsed ``ChatResponse`` shape.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import base64
import json
from unittest.mock import MagicMock

import httpx
import pytest

from llmkit import ImageBlock, Message, Role, TextBlock
from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError, LLMKitAuthError, LLMKitNotSupportedError, LLMKitProviderError, LLMKitQuotaError, LLMKitRateLimitError
from llmkit.providers.ollama import OllamaProvider
from llmkit.providers.ollama.payload import _parse_stream_line


class TestOllamaTransportErrors:
    """Raw httpx transport errors map to LLMKitProviderError."""

    def test_complete_transport_error_wrapped(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.complete(CompletionRequest("llava", [Message(Role.USER, "hi")]))

    def test_embed_transport_error_wrapped(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.embed("nomic", ["hi"])

    def test_list_models_transport_error_wrapped(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.get.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            client.list_models()

    def test_exact_tokens_transport_error_wrapped_at_provider(self):
        # The provider-level second layer: a transport that leaks a
        # raw httpx/OSError face still lands typed from exact_tokens.
        client = OllamaProvider(base_url="http://x:11434")
        client._transport = MagicMock()
        client._transport.post.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="ollama transport failed"):
            client.exact_tokens("hi", "llava")

    def test_list_models_transport_error_wrapped_at_provider(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport = MagicMock()
        client._transport.get.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="ollama transport failed"):
            client.list_models()

    def test_stream_transport_error_wrapped(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.stream.side_effect = httpx.ConnectError("refused")
        with pytest.raises(LLMKitProviderError, match="transport error"):
            list(client.complete_stream(CompletionRequest("llava", [Message(Role.USER, "hi")])))


def _mock_response(status: int = 200, json_payload: dict | None = None, text: str = ""):
    r = MagicMock()
    r.status_code = status
    r.text = text or json.dumps(json_payload or {})
    r.content = r.text.encode("utf-8")
    r.json.return_value = json_payload or {}
    return r


class TestOllamaConfig:
    """Per-subclass kwarg validation."""

    def test_unknown_kwarg_raises(self):
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            OllamaProvider(base_urll="http://x:11434")  # typo

    def test_known_kwargs_accepted(self):
        # Sanity check: the legitimate kwargs still work.
        p = OllamaProvider(base_url="http://x:11434", timeout=10.0)
        assert p.base_url == "http://x:11434"
        assert p.timeout == 10.0


class TestOllamaComplete:
    def test_basic_text_only(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200,
            {
                "model": "llava",
                "message": {"role": "assistant", "content": "hi"},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 5,
                "eval_count": 2,
            },
        )
        resp = client.complete(
            CompletionRequest("llava",
            [Message(Role.SYSTEM, "be brief"), Message(Role.USER, "hello")]),
        )
        assert resp.text == "hi"
        assert resp.provider == "ollama"
        assert resp.model == "llava"
        assert resp.finish_reason == "stop"
        assert resp.usage == {"input_tokens": 5, "output_tokens": 2, "cached_input_tokens": None, "cache_creation_input_tokens": None, "reasoning_tokens": None}

        # Verify wire shape: single /api/chat call, no images key.
        client._transport._client.post.assert_called_once()
        url, kwargs = client._transport._client.post.call_args[0], client._transport._client.post.call_args[1]
        assert url == ("http://x:11434/api/chat",)
        payload = kwargs["json"]
        assert payload["model"] == "llava"
        assert payload["messages"] == [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
        ]
        assert "images" not in payload["messages"][1]
        assert payload["stream"] is False

    def test_vision_encodes_image(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "a diagram"}}
        )
        png_bytes = b"\x89PNG_FAKE"
        resp = client.complete(
            CompletionRequest("llava",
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
        assert resp.text == "a diagram"
        payload = client._transport._client.post.call_args[1]["json"]
        user_msg = payload["messages"][0]
        assert user_msg["content"] == "What is this?"
        assert user_msg["images"] == [base64.b64encode(png_bytes).decode("ascii")]

    def test_format_schema_nonstrict_maps_to_json_mode(self):
        # spec 105: a plain dict is non-strict,
        # so it maps to Ollama's loose "json" free-form mode -- NOT the
        # schema dict (the schema body is not sent in non-strict mode).
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "{}"}}
        )
        schema = {"type": "object", "properties": {"x": {"type": "number"}}}
        client.complete(CompletionRequest("llava", [Message(Role.USER, "x")], format_schema=schema))
        payload = client._transport._client.post.call_args[1]["json"]
        assert payload["format"] == "json"

    def test_response_schema_nonstrict_maps_to_json_mode(self):
        # spec 105: ResponseSchema(strict=False) is "free-form JSON
        # mode where supported" -- the contract maps it to Ollama's
        # loose "json" (not the schema dict).
        from llmkit import ResponseSchema

        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "{}"}}
        )
        body = {"type": "object", "properties": {"x": {"type": "number"}}}
        rs = ResponseSchema(name="answer", schema=body, strict=False)
        client.complete(CompletionRequest("llava", [Message(Role.USER, "x")], format_schema=rs))
        payload = client._transport._client.post.call_args[1]["json"]
        assert payload["format"] == "json"

    def test_response_schema_strict_maps_to_schema_dict(self):
        # spec 105: strict=True is grammar-enforced structured output
        # on Ollama -- the schema dict goes on the wire as the format
        # field (no separate strict flag exists in the API).
        from llmkit import ResponseSchema

        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "{}"}}
        )
        body = {"type": "object", "properties": {"x": {"type": "number"}}}
        rs = ResponseSchema(name="answer", schema=body, strict=True)
        client.complete(CompletionRequest("llava", [Message(Role.USER, "x")], format_schema=rs))
        payload = client._transport._client.post.call_args[1]["json"]
        assert payload["format"] == body

    def test_dict_with_strict_key_is_nonstrict_json_mode(self):
        # spec 105: a dict IS the raw schema body and is
        # always non-strict, so it maps to the loose "json" mode. A
        # "strict" key is an ordinary JSON Schema keyword, not a magic
        # flag -- it does not change the mapping.
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "{}"}, "done": True, "done_reason": "stop"}
        )
        body = {"strict": True, "name": "answer", "type": "object"}
        client.complete(CompletionRequest("llava", [Message(Role.USER, "x")], format_schema=body))
        payload = client._transport._client.post.call_args.kwargs["json"]
        # Non-strict dict -> loose "json" mode, not the schema body.
        assert payload["format"] == "json"

    def test_empty_messages_raises(self):
        client = OllamaProvider()
        with pytest.raises(LLMKitRequestError, match="at least one message"):
            client.complete(CompletionRequest("llava", []))

    def test_401_maps_to_auth_error(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(401, text="unauthorized")
        with pytest.raises(LLMKitAuthError):
            client.complete(CompletionRequest("llava", [Message(Role.USER, "hi")]))

    def test_429_maps_to_rate_limit_error(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(429, text="slow down")
        with pytest.raises(LLMKitRateLimitError):
            client.complete(CompletionRequest("llava", [Message(Role.USER, "hi")]))

    def test_403_insufficient_credits_maps_to_quota_error(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            403,
            json_payload={"error": "Insufficient credits"},
        )
        with pytest.raises(LLMKitQuotaError):
            client.complete(CompletionRequest("llava", [Message(Role.USER, "hi")]))

    def test_429_billing_phrase_maps_to_quota_error(self):
        # Ollama 429s run the base phrase stage: the JSON phrase list
        # (["insufficient credit", "insufficient credits"]) matches
        # the error string field -> LLMKitQuotaError (spec 090).
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            429,
            json_payload={"error": "Insufficient credits"},
        )
        with pytest.raises(LLMKitQuotaError):
            client.complete(CompletionRequest("llava", [Message(Role.USER, "hi")]))

    def test_500_maps_to_provider_error(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(500, text="boom")
        with pytest.raises(LLMKitProviderError) as ei:
            client.complete(CompletionRequest("llava", [Message(Role.USER, "hi")]))
        assert ei.value.status == 500

    def test_403_quota_error_message_is_extracted_field_not_raw_body(self):
        # The 403 LLMKitQuotaError message is the
        # extracted error-message field (Ollama's bare "error" string),
        # never the raw response body: the JSON carries non-message
        # noise fields (echoed HTML), and a raw-body dump would leak
        # them into the message and fail the asserts below.
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            403,
            json_payload={
                "error": "Insufficient credits",
                "debug_html": "RAWBODY-NOISE-<html>echoed prompt billing</html>-RAWBODY-NOISE",
            },
        )
        with pytest.raises(LLMKitQuotaError) as ei:
            client.complete(CompletionRequest("llava", [Message(Role.USER, "hi")]))
        assert ei.value.message == "Insufficient credits"
        assert "RAWBODY-NOISE" not in ei.value.message
        assert "echoed prompt" not in ei.value.message


    def test_402_status_maps_to_quota_error(self):
        """HTTP 402 (Payment Required) → LLMKitQuotaError via status code path."""
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            402,
            json_payload={"error": "Payment required"},
        )
        with pytest.raises(LLMKitQuotaError):
            client.complete(CompletionRequest("llava", [Message(Role.USER, "hi")]))

    def test_429_no_billing_signal_maps_to_rate_limit(self):
        """429 without a billing code or phrase → LLMKitRateLimitError
        (fail-toward-retryable; spec 090)."""
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            429,
            json_payload={"error": "Billing limit exceeded"},
        )
        with pytest.raises(LLMKitRateLimitError):
            client.complete(CompletionRequest("llava", [Message(Role.USER, "hi")]))

    def test_429_plain_rate_limit(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            429,
            json_payload={"error": "Too many requests"},
        )
        with pytest.raises(LLMKitRateLimitError):
            client.complete(CompletionRequest("llava", [Message(Role.USER, "hi")]))


class TestOllamaEmbed:
    def test_batch(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"embeddings": [[0.1, 0.2], [0.3, 0.4]]}
        )
        out = client.embed("nomic-embed-text", ["a", "b"])
        assert out == [[0.1, 0.2], [0.3, 0.4]]
        payload = client._transport._client.post.call_args[1]["json"]
        assert payload == {"model": "nomic-embed-text", "input": ["a", "b"]}

    def test_empty_input(self):
        client = OllamaProvider()
        assert client.embed("nomic-embed-text", []) == []

    def test_count_mismatch_raises(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"embeddings": [[0.1]]}  # one vector for two inputs
        )
        with pytest.raises(LLMKitProviderError, match="returned 1 embeddings"):
            client.embed("nomic-embed-text", ["a", "b"])


class TestOllamaListModels:
    def test_returns_names(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(
            200,
            {"models": [{"name": "llava:latest"}, {"name": "nomic-embed-text"}]},
        )
        assert client.list_models() == ["llava:latest", "nomic-embed-text"]


# -- keep_alive passthrough ------------------------------------


class TestOllamaKeepAlive:
    def test_keep_alive_passthrough(self):
        """keep_alive is placed as a top-level field in the Ollama payload."""
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "ok"}, "done": True, "done_reason": "stop"}
        )
        client.complete(
            CompletionRequest("llava", [Message(Role.USER, "hi")],
            options={"keep_alive": "5m"}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["keep_alive"] == "5m"
        # keep_alive should NOT be inside the options sub-dict.
        if "options" in payload:
            assert "keep_alive" not in payload["options"]

    def test_keep_alive_not_set_when_absent(self):
        """No keep_alive in payload when not in options."""
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "ok"}, "done": True, "done_reason": "stop"}
        )
        client.complete(CompletionRequest("llava", [Message(Role.USER, "hi")]))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert "keep_alive" not in payload

    def test_keep_alive_with_other_options(self):
        """keep_alive is extracted while other options go to the options dict."""
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "ok"}, "done": True, "done_reason": "stop"}
        )
        client.complete(
            CompletionRequest("llava", [Message(Role.USER, "hi")],
            options={"keep_alive": "10m", "temperature": 0.7}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["keep_alive"] == "10m"
        assert payload["options"]["temperature"] == 0.7


# -- format: "json" simple JSON mode ----------------------------


class TestOllamaFormatJson:
    def test_format_json_mode(self):
        """options.format='json' sets the format field to 'json'."""
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "{\"x\": 1}"}, "done": True, "done_reason": "stop"}
        )
        client.complete(
            CompletionRequest("llava", [Message(Role.USER, "give me json")],
            options={"format": "json"}),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert payload["format"] == "json"

    def test_format_json_not_set_when_absent(self):
        """No format field in payload when not in options."""
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "ok"}, "done": True, "done_reason": "stop"}
        )
        client.complete(CompletionRequest("llava", [Message(Role.USER, "hi")]))
        payload = client._transport._client.post.call_args.kwargs["json"]
        assert "format" not in payload

    def test_format_schema_strict_overrides_simple_format(self):
        """format_schema (structured schema) takes precedence over simple format."""
        from llmkit import ResponseSchema

        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "{}"}, "done": True, "done_reason": "stop"}
        )
        schema = {"type": "object", "properties": {"x": {"type": "number"}}}
        client.complete(
            CompletionRequest("llava", [Message(Role.USER, "x")],
            options={"format": "json"},
            format_schema=ResponseSchema(name="answer", schema=schema, strict=True)),
        )
        payload = client._transport._client.post.call_args.kwargs["json"]
        # The strict schema (grammar-enforced) overrides the simple format.
        assert payload["format"] == schema


# --- Streaming tests --------------------------------------------------


def _stream_response(lines: list[str]) -> MagicMock:
    """Build a mock httpx response whose ``stream()`` returns a context
    manager that yields a response whose ``iter_lines()`` returns the
    given lines. Used to fake Ollama's line-delimited JSON streaming
    protocol.
    """

    cm = MagicMock()
    cm.__enter__.return_value.iter_lines.return_value = iter(lines)
    cm.__enter__.return_value.status_code = 200
    cm.__enter__.return_value.read = MagicMock()
    return cm


class TestOllamaToolCalls:
    def _provider(self) -> OllamaProvider:
        return OllamaProvider(base_url="http://x:11434")

    def test_tool_passed_in_payload(self):
        from llmkit import Tool
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "", "tool_calls": []}, "done": True, "done_reason": "stop"}
        )
        tools = [Tool(name="get_weather", description="Get weather",
                      parameters={"type": "object", "properties": {"city": {"type": "string"}}})]
        p.complete(CompletionRequest("llama3.2", [Message(Role.USER, "What's the weather?")], tools=tools))
        # Inspect the request payload sent to /api/chat.
        call = p._transport._client.post.call_args
        payload = call.kwargs.get("json") or call.args[1]
        assert "tools" in payload
        assert payload["tools"][0]["type"] == "function"
        assert payload["tools"][0]["function"]["name"] == "get_weather"

    def test_tool_call_parsed_in_response(self):
        # Ollama wire shape: arguments is a dict (not a JSON string).
        from llmkit import Tool
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.post.return_value = _mock_response(
            200, {
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "functions.get_weather:0",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "Paris"},
                        },
                    }],
                },
                "done": True,
                "done_reason": "stop",
            }
        )
        resp = p.complete(
            CompletionRequest("llama3.2", [Message(Role.USER, "weather?")],
            tools=[Tool(name="get_weather", description="x", parameters={})]),
        )
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].id == "functions.get_weather:0"
        assert resp.tool_calls[0].name == "get_weather"
        assert resp.tool_calls[0].arguments == {"city": "Paris"}

    def test_tool_call_parsed_with_string_arguments_fallback(self):
        # Defensive: some Ollama versions / OpenAI-compat proxies
        # serialise arguments to a JSON string. The parser handles
        # both shapes; only dict is canonical for Ollama.
        from llmkit import Tool
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.post.return_value = _mock_response(
            200, {
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Paris"}',
                        },
                    }],
                },
                "done": True,
                "done_reason": "stop",
            }
        )
        resp = p.complete(
            CompletionRequest("llama3.2", [Message(Role.USER, "weather?")],
            tools=[Tool(name="get_weather", description="x", parameters={})]),
        )
        assert resp.tool_calls[0].arguments == {"city": "Paris"}

    def test_tool_call_with_null_arguments_does_not_crash(self):
        # Ollama sometimes returns
        # ``function.arguments`` as the JSON literal null. The
        # response parser must coerce that to a dict (not pass
        # None to ToolCall which would crash the dataclass).
        from llmkit import Tool
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.post.return_value = _mock_response(
            200, {
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "tc_1",
                        "function": {
                            "name": "ping",
                            "arguments": None,  # JSON null on the wire
                        },
                    }],
                },
                "done": True,
                "done_reason": "stop",
            },
        )
        resp = p.complete(CompletionRequest("llama3.2", [Message(Role.USER, "x")], tools=[
            Tool(name="ping", description="x", parameters={}),
        ]))
        assert len(resp.tool_calls) == 1
        # The dataclass receives a dict, not None.
        assert resp.tool_calls[0].arguments == {}
        # Also: the JSON-encoded "null" string.
        p._transport._client.post.return_value = _mock_response(
            200, {
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "tc_2",
                        "function": {"name": "ping", "arguments": "null"},
                    }],
                },
                "done": True,
                "done_reason": "stop",
            },
        )
        resp2 = p.complete(CompletionRequest("llama3.2", [Message(Role.USER, "x")], tools=[
            Tool(name="ping", description="x", parameters={}),
        ]))
        # Empty-dict is fine: the JSON "null" is a no-arg call.
        assert resp2.tool_calls[0].arguments is not None
        assert resp2.tool_calls[0].arguments == {}

    def test_tool_use_block_uses_dict_arguments(self):
        # The wire shape for assistant-with-tool-call messages must
        # use a dict for arguments, not a JSON string: _json.dumps()
        # would 400 on the multi-turn path.
        from llmkit import ToolResultBlock, ToolUseBlock
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "ok"}, "done": True, "done_reason": "stop"}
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
        p.complete(CompletionRequest("llama3.2", messages))
        call = p._transport._client.post.call_args
        payload = call.kwargs.get("json") or call.args[1]
        assistant_msgs = [m for m in payload["messages"] if m["role"] == "assistant"]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}

    def test_tool_result_message_translates(self):
        # Role.TOOL messages should be passed through to the wire
        # as one tool message per ToolResultBlock. Ollama's
        # canonical shape uses ``tool_name`` (looked up from the
        # preceding assistant message); the ``tool_call_id`` is
        # also sent for older versions.
        from llmkit import ToolResultBlock, ToolUseBlock
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "ok"}, "done": True, "done_reason": "stop"}
        )
        messages = [
            Message(Role.USER, "weather?"),
            Message(Role.ASSISTANT, [
                ToolUseBlock(id="call_1", name="get_weather",
                             input={"city": "Paris"}),
            ]),
            Message(Role.TOOL, [
                ToolResultBlock(tool_call_id="call_1", content='{"temp": 18}'),
            ]),
        ]
        p.complete(CompletionRequest("llama3.2", messages))
        call = p._transport._client.post.call_args
        payload = call.kwargs.get("json") or call.args[1]
        # Find the tool message.
        tool_msgs = [m for m in payload["messages"] if m["role"] == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["tool_call_id"] == "call_1"
        # tool_name is looked up from the preceding assistant
        # message's ToolUseBlock.
        assert tool_msgs[0]["tool_name"] == "get_weather"
        assert tool_msgs[0]["content"] == '{"temp": 18}'

    def test_tool_result_index_resolves_ollama_style_id(self):
        # The boundary validator guarantees
        # every result's id has a preceding open call, so the
        # extraction-from-id fallback is DEAD (deleted). A well-formed
        # Ollama-style id resolves through the index; the unmatched
        # shape is refused at the boundary (test below).
        from llmkit import ToolResultBlock, ToolUseBlock
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "ok"}, "done": True, "done_reason": "stop"}
        )
        messages = [
            Message(Role.USER, "weather?"),
            Message(Role.ASSISTANT, [
                ToolUseBlock(
                    id="functions.get_weather:0", name="get_weather", input={},
                ),
            ]),
            Message(Role.TOOL, [
                ToolResultBlock(
                    tool_call_id="functions.get_weather:0",
                    content='{"temp": 18}',
                ),
            ]),
        ]
        p.complete(CompletionRequest("llama3.2", messages))
        call = p._transport._client.post.call_args
        payload = call.kwargs.get("json") or call.args[1]
        tool_msgs = [m for m in payload["messages"] if m["role"] == "tool"]
        assert tool_msgs[0]["tool_name"] == "get_weather"

    def test_unmatched_tool_result_refused_at_boundary(self):
        # The old silent id-extraction fallback
        # (a result with no preceding call got its name parsed out of
        # the id, or '') is dead -- the boundary validator refuses the
        # unmatched shape for every provider alike.
        import pytest
        from llmkit import ToolResultBlock
        from llmkit.errors import LLMKitRequestError
        from llmkit.messages import validate_messages
        with pytest.raises(LLMKitRequestError, match="no preceding open ToolUseBlock"):
            validate_messages([
                Message(Role.USER, "weather?"),
                Message(Role.TOOL, [
                    ToolResultBlock(
                        tool_call_id="functions.get_weather:0",
                        content='{"temp": 18}',
                    ),
                ]),
            ])


class TestOllamaCompleteStream:
    def _provider(self) -> OllamaProvider:
        from llmkit import StreamChunk
        # Sanity: StreamChunk is exported.
        assert StreamChunk is not None
        return OllamaProvider(base_url="http://x:11434")

    def test_yields_deltas_from_snapshots(self):
        # Ollama's /api/chat streaming spec sends ``content`` as the
        # delta since the previous chunk, NOT a cumulative snapshot --
        # cloud thinking models (kimi, gemma4 cloud) emit
        # non-cumulative deltas. The test fixtures are deltas, the
        # expected output is the same deltas.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            json.dumps({"message": {"content": "Hello"}, "done": False}),
            json.dumps({"message": {"content": ", "}, "done": False}),
            json.dumps({"message": {"content": "world"}, "done": False}),
            json.dumps({
                "message": {"content": "!"},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 3,
                "eval_count": 4,
            }),
        ])
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")])
        ))
        # Four deltas (three content + one final terminator).
        assert [c.text for c in chunks] == ["Hello", ", ", "world", "!"]
        # The final chunk has finish_reason and usage.
        final = chunks[-1]
        assert final.finish_reason == "stop"
        assert final.usage == {"input_tokens": 3, "output_tokens": 4, "cached_input_tokens": None, "cache_creation_input_tokens": None, "reasoning_tokens": None}

    def test_skips_empty_content_chunks(self):
        # Cloud models with thinking emit many chunks with
        # ``content=""`` and a non-empty ``thinking`` field; we drop
        # ``thinking`` and skip the empty ``content`` chunks so the
        # consumer doesn't see a
        # flood of zero-length deltas during thinking.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            # Thinking chunk: content="", thinking="step 1"
            json.dumps({
                "message": {"content": "", "thinking": "step 1..."},
                "done": False,
            }),
            # Thinking chunk: content="", thinking="step 2"
            json.dumps({
                "message": {"content": "", "thinking": "step 2..."},
                "done": False,
            }),
            # Real answer chunk: content="4"
            json.dumps({"message": {"content": "4"}, "done": False}),
            json.dumps({
                "message": {"content": ""},
                "done": True,
                "done_reason": "stop",
            }),
        ])
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")],
            # None preserves thinking; this pin holds the
            # OPT-OUT side.
            include_reasoning=False),
        ))
        # The two thinking chunks (content="") are skipped; the
        # one answer chunk and the final terminator (also content="")
        # are emitted. The final terminator's text is "" but it
        # carries the finish_reason.
        assert [c.text for c in chunks] == ["4", ""]
        assert chunks[-1].finish_reason == "stop"

    def test_non_cumulative_chunks_emit_directly(self):
        # Cloud thinking models (kimi, gemma4 cloud) emit chunks that
        # are NOT prefix-extensions: computing deltas with
        # ``full_text[len(prev_text):]`` treats each chunk as a
        # cumulative snapshot, and Python negative-index slice
        # semantics return the whole string when the slice is out of
        # range. The mock mimics the non-cumulative shape: 3
        # independent deltas plus a final empty terminator.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            json.dumps({"message": {"content": '{"a'}, "done": False}),
            json.dumps({"message": {"content": '":1,'}, "done": False}),
            json.dumps({"message": {"content": '"b":2}'}, "done": False}),
            json.dumps({
                "message": {"content": ""},
                "done": True,
                "done_reason": "stop",
            }),
        ])
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")])
        ))
        # The three non-cumulative deltas are emitted as-is. The
        # final chunk has empty text but carries the finish_reason.
        assert [c.text for c in chunks] == ['{"a', '":1,', '"b":2}', ""]
        assert chunks[-1].finish_reason == "stop"
        # The consumer can concatenate the texts to recover the
        # full answer.
        assert "".join(c.text for c in chunks) == '{"a":1,"b":2}'

    def test_thinking_field_silently_dropped(self):
        # Cloud thinking-capable models (kimi, gemma4 cloud) emit
        # ``message.thinking`` in addition to ``message.content``; the
        # field is not surfaced. The test verifies that it does not
        # influence the emitted chunks -- the consumer sees only the
        # content deltas.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            json.dumps({
                "message": {"content": "", "thinking": "Reasoning step 1..."},
                "done": False,
            }),
            json.dumps({
                "message": {"content": "42", "thinking": "Final answer is 42"},
                "done": False,
            }),
            json.dumps({
                "message": {"content": "", "thinking": ""},
                "done": True,
                "done_reason": "stop",
            }),
        ])
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")],
            # None preserves thinking; this pin holds the
            # OPT-OUT side.
            include_reasoning=False),
        ))
        # The thinking content does not appear in any chunk's text.
        assert [c.text for c in chunks] == ["42", ""]
        # The raw payload is preserved on the non-final chunk for
        # callers who want to inspect it.
        # The first chunk's raw has the thinking payload.
        assert "thinking" in chunks[0].raw["message"]

    def test_401_raises_pre_stream(self):
        from llmkit.errors import LLMKitAuthError
        p = self._provider()
        p._transport._client = MagicMock()
        cm = MagicMock()
        cm.__enter__.return_value.status_code = 401
        cm.__enter__.return_value.text = "unauthorized"
        cm.__enter__.return_value.read = MagicMock()
        p._transport._client.stream.return_value = cm
        with pytest.raises(LLMKitAuthError):
            list(p.complete_stream(CompletionRequest("llama3.2", [Message(Role.USER, "hi")])))

    def test_empty_messages_raises(self):
        p = self._provider()
        with pytest.raises(LLMKitRequestError):
            list(p.complete_stream(CompletionRequest("llama3.2", [])))

    def test_streaming_with_tools_no_crash(self):
        """Streaming with tools no longer raises LLMKitNotSupportedError.

        The call works — models
        (Qwen 3.6, Kimi K2.7) write tool calls as text delta rather
        than structured ToolCall events in the stream. This is a
        model-level behavior, not a code-level error. Non-streaming
        complete() is required for structured tool call extraction.
        """
        p = self._provider()
        p._transport._client = MagicMock()
        lines = [
            '{"message":{"role":"assistant","content":"`","delta":true},"done":false}',
            '{"message":{"role":"assistant","content":"calculator("},"done":false}',
            '{"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}',
        ]
        p._transport._client.stream.return_value = _stream_response(lines)
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")],
            options={"tools": [{"name": "x"}]}),
        ))
        # Should get chunks, not raise
        assert len(chunks) > 0


    def test_streaming_with_tools_kwarg_no_crash(self):
        """Streaming with tools via kwarg no longer raises LLMKitNotSupportedError."""
        from llmkit import Tool
        p = self._provider()
        p._transport._client = MagicMock()
        tools = [Tool(name="get_weather", description="x", parameters={})]
        lines = [
            '{"message":{"role":"assistant","content":"ok","delta":true},"done":false}',
            '{"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}',
        ]
        p._transport._client.stream.return_value = _stream_response(lines)
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")], tools=tools),
        ))
        assert len(chunks) > 0


    def test_tool_choice_kwarg_accepted(self):
        # ``LLMClient.complete_stream`` always
        # forwards ``tool_choice=None`` to the provider. The kwarg is
        # accepted for parity with Anthropic / OpenAI providers and the
        # base class, but is not forwarded to Ollama's body (the
        # ``tools=`` gate is the real check on tool use).
        p = self._provider()
        p._transport._client = MagicMock()
        # Each call needs a fresh mock: ``_stream_response`` builds
        # an iterator from the lines, which is single-use; the first
        # ``complete_stream`` call consumes the iterator and a second
        # call would fall through to the ``finally`` block (truncated
        # chunk, no ``finish_reason``).
        p._transport._client.stream.return_value = _stream_response([
            json.dumps({
                "message": {"content": "ok"},
                "done": True,
                "done_reason": "stop",
            }),
        ])
        # Pass tool_choice= explicitly -- must not raise TypeError.
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")], tool_choice="auto"),
        ))
        assert chunks[-1].finish_reason == "stop"
        # Default of None is also accepted. Reset the mock so the
        # second call gets a fresh iterator.
        p._transport._client.stream.return_value = _stream_response([
            json.dumps({
                "message": {"content": "ok"},
                "done": True,
                "done_reason": "stop",
            }),
        ])
        chunks2 = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")])
        ))
        assert chunks2[-1].finish_reason == "stop"

    def test_truncated_yields_final_chunk(self):
        # A stream that ends without ``done: true``
        # (e.g. connection cut, server stall) must yield a final chunk
        # with ``truncated=True`` so the caller can tell the stream
        # was cut rather than complete with no finish reason.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            json.dumps({"message": {"content": "partial"}, "done": False}),
            # No done: true -- stream ends abruptly.
        ])
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")])
        ))
        # We get the partial text + a truncated terminator.
        assert chunks[-1].truncated is True
        assert chunks[-1].finish_reason is None
        assert chunks[-1].text == ""
        # The first chunk carries the partial text.
        assert chunks[0].text == "partial"
        assert chunks[0].truncated is False

    def test_clean_exit_has_no_truncated(self):
        # A clean stream (done: true) must NOT produce a
        # truncated chunk; the final chunk's truncated flag is False.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            json.dumps({"message": {"content": "hi"}, "done": False}),
            json.dumps({
                "message": {"content": "hi"},
                "done": True,
                "done_reason": "stop",
            }),
        ])
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")])
        ))
        # No truncated chunk at all.
        assert all(not c.truncated for c in chunks)
        assert chunks[-1].finish_reason == "stop"

    def test_malformed_json_raises(self):
        from llmkit.errors import LLMKitProviderError
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(["not json"])
        with pytest.raises(LLMKitProviderError):
            list(p.complete_stream(CompletionRequest("llama3.2", [Message(Role.USER, "hi")])))

    def test_format_schema_no_best_effort_warning(self, caplog):
        # spec 105: on a local model, format_schema is
        # grammar-enforced
        # (schema dict) or free-form "json" mode; neither needs a
        # warning. Only the -cloud gate fails, and it does so loudly.
        import logging
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "{}"}, "done": True, "done_reason": "stop"}
        )
        with caplog.at_level(logging.WARNING, logger="llmkit"):
            p.complete(CompletionRequest("llama3.2", [Message(Role.USER, "hi")],
                       format_schema={"type": "object"}))
        assert not caplog.records

    # -- spec 105: the -cloud structured-output gate ----------

    def test_format_schema_cloud_model_raises_not_supported(self):
        # Ollama Cloud silently ignores structured outputs (200 OK,
        # non-JSON text); the gate fails loud up front instead.
        p = self._provider()
        p._transport._client = MagicMock()
        with pytest.raises(LLMKitNotSupportedError, match="cloud"):
            p.complete(
                CompletionRequest("gpt-oss:120b-cloud", [Message(Role.USER, "hi")],
                format_schema={"type": "object"}),
            )
        # Must fail before any HTTP call.
        p._transport._client.post.assert_not_called()

    def test_format_schema_cloud_model_strict_raises_too(self):
        # The gate covers BOTH strict and non-strict (silently-ignored
        # in either mode).
        from llmkit import ResponseSchema

        p = self._provider()
        p._transport._client = MagicMock()
        rs = ResponseSchema(name="answer", schema={"type": "object"}, strict=True)
        with pytest.raises(LLMKitNotSupportedError, match="cloud"):
            p.complete(CompletionRequest("gpt-oss:120b-cloud", [Message(Role.USER, "hi")],
                       format_schema=rs))
        p._transport._client.post.assert_not_called()

    def test_no_format_schema_cloud_model_is_allowed(self):
        # The gate is specific to structured outputs: a cloud model
        # with no format_schema completes normally.
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.post.return_value = _mock_response(
            200, {"message": {"content": "{}"}, "done": True, "done_reason": "stop"}
        )
        p.complete(CompletionRequest("gpt-oss:120b-cloud", [Message(Role.USER, "hi")]))
        p._transport._client.post.assert_called_once()

    def test_cloud_gate_identical_order_all_four_variants(self):
        # Cloud + format_schema + empty-messages is the
        # overlapping input where the old code diverged -- the two
        # stream variants ran the empty-messages check BEFORE the gate
        # (raising LLMKitConfigurationError) while complete/acomplete
        # ran the gate first (raising LLMKitNotSupportedError). Now all four
        # variants raise LLMKitNotSupportedError, because the gate is hoisted
        # to the top of every variant.
        import asyncio
        p = self._provider()
        p._transport._client = MagicMock()
        schema = {"type": "object"}
        model = "gpt-oss:120b-cloud"

        def _run_async():
            async def _inner():
                with pytest.raises(LLMKitNotSupportedError, match="cloud"):
                    await p.acomplete(CompletionRequest(model, [], format_schema=schema))
                # acomplete_stream is an async generator: the gate
                # raises on first __anext__, not on the call.
                agen = p.acomplete_stream(CompletionRequest(model, [], format_schema=schema))
                with pytest.raises(LLMKitNotSupportedError, match="cloud"):
                    await agen.__anext__()
                await agen.aclose()
            asyncio.run(_inner())

        # Non-streaming pair: gate first (already so).
        with pytest.raises(LLMKitNotSupportedError, match="cloud"):
            p.complete(CompletionRequest(model, [], format_schema=schema))
        # Streaming pair: gate must now beat the empty-messages check.
        _run_async()
        # No HTTP call from any variant.
        p._transport._client.post.assert_not_called()


    # -- streaming-with-tools: structured tool call extraction (spec 096) -----

    def test_streaming_tool_call_extracted(self):
        """Streaming with tools: structured tool_calls are extracted."""
        from llmkit import Tool
        p = self._provider()
        p._transport._client = MagicMock()
        lines = [
            json.dumps({
                "message": {
                    "role": "assistant",
                    "content": "",
                    "thinking": "I should call get_weather.",
                },
                "done": False,
            }),
            json.dumps({
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_abc123",
                        "function": {
                            "index": 0,
                            "name": "get_weather",
                            "arguments": {"city": "London"},
                        },
                    }],
                },
                "done": False,
            }),
            json.dumps({
                "message": {"role": "assistant", "content": ""},
                "done": False,
            }),
            json.dumps({
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 50,
                "eval_count": 20,
            }),
        ]
        p._transport._client.stream.return_value = _stream_response(lines)
        tools = [Tool(name="get_weather", description="Get weather", parameters={"type": "object", "properties": {"city": {"type": "string"}}})]
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "What is the weather?")],
            tools=tools),
        ))

        # Tool calls should be on the final (done) chunk.
        final = chunks[-1]
        assert final.finish_reason == "tool_calls"  # a tool turn
        assert len(final.tool_calls) == 1
        tc = final.tool_calls[0]
        assert tc.id == "call_abc123"
        assert tc.name == "get_weather"
        assert tc.arguments == {"city": "London"}

    def test_streaming_tool_call_arguments_as_string(self):
        """Arguments as JSON string are parsed to dict."""
        from llmkit import Tool
        p = self._provider()
        p._transport._client = MagicMock()
        lines = [
            json.dumps({
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {
                            "index": 0,
                            "name": "search",
                            "arguments": '{"query": "hello"}',
                        },
                    }],
                },
                "done": False,
            }),
            json.dumps({
                "message": {"content": ""},
                "done": True,
                "done_reason": "stop",
            }),
        ]
        p._transport._client.stream.return_value = _stream_response(lines)
        tools = [Tool(name="search", description="Search", parameters={})]
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")], tools=tools),
        ))
        tc = chunks[-1].tool_calls[0]
        assert tc.arguments == {"query": "hello"}

    def test_streaming_multiple_tool_calls(self):
        """Multiple tool calls in one chunk are all extracted."""
        from llmkit import Tool
        p = self._provider()
        p._transport._client = MagicMock()
        lines = [
            json.dumps({
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {"index": 0, "name": "get_weather", "arguments": {"city": "London"}},
                        },
                        {
                            "id": "call_2",
                            "function": {"index": 1, "name": "get_weather", "arguments": {"city": "Paris"}},
                        },
                    ],
                },
                "done": False,
            }),
            json.dumps({
                "message": {"content": ""},
                "done": True,
                "done_reason": "stop",
            }),
        ]
        p._transport._client.stream.return_value = _stream_response(lines)
        tools = [Tool(name="get_weather", description="Get weather", parameters={})]
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "weather for London and Paris")],
            tools=tools),
        ))
        assert len(chunks[-1].tool_calls) == 2
        assert chunks[-1].tool_calls[0].arguments == {"city": "London"}
        assert chunks[-1].tool_calls[1].arguments == {"city": "Paris"}

    def test_streaming_tool_calls_on_truncated_chunk(self):
        """Pending tool calls are flushed on a truncated chunk."""
        from llmkit import Tool
        p = self._provider()
        p._transport._client = MagicMock()
        lines = [
            json.dumps({
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_x",
                        "function": {"index": 0, "name": "get_weather", "arguments": {"city": "Tokyo"}},
                    }],
                },
                "done": False,
            }),
            # Stream ends without done: true -- truncated.
        ]
        p._transport._client.stream.return_value = _stream_response(lines)
        tools = [Tool(name="get_weather", description="x", parameters={})]
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")], tools=tools),
        ))
        # The truncated chunk should carry the tool calls.
        truncated = chunks[-1]
        assert truncated.truncated is True
        assert len(truncated.tool_calls) == 1
        assert truncated.tool_calls[0].name == "get_weather"

    def test_streaming_tools_forwarded_in_payload(self):
        """Tools are forwarded in the streaming request payload."""
        from llmkit import Tool
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop"}),
        ])
        tools = [Tool(name="get_weather", description="Get weather", parameters={"type": "object"})]
        list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")], tools=tools),
        ))
        # Check the payload sent to the stream
        call_args = p._transport._client.stream.call_args
        payload = call_args.kwargs.get("json", {})
        assert "tools" in payload
        assert payload["tools"][0]["function"]["name"] == "get_weather"

    def test_streaming_no_tools_no_tool_calls_in_output(self):
        """Without tools, no tool_calls appear in chunks."""
        p = self._provider()
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            json.dumps({"message": {"content": "hello"}, "done": False}),
            json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop"}),
        ])
        chunks = list(p.complete_stream(
            CompletionRequest("llama3.2", [Message(Role.USER, "hi")]),
        ))
        for ch in chunks:
            assert ch.tool_calls == []


# -- provider parity tests ----------------------------------------

class TestOllamaStreamConnectTimeout:
    """Mirror of Anthropic's test_stream_connect_timeout_kwarg_and_wiring."""

    def test_kwarg_accepted_and_default(self):
        p = OllamaProvider(base_url="http://x:11434", stream_connect_timeout=7.5)
        assert p.stream_connect_timeout == 7.5
        assert OllamaProvider(base_url="http://x:11434").stream_connect_timeout == 5.0

    def test_wiring_in_complete_stream(self):
        p = OllamaProvider(base_url="http://x:11434", stream_connect_timeout=9.0)
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response([
            json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop"}),
        ])
        list(p.complete_stream(CompletionRequest("llama3.2", [Message(Role.USER, "x")])))
        timeout = p._transport._client.stream.call_args.kwargs["timeout"]
        assert timeout.connect == 9.0
        assert timeout.read == p.stream_timeout

    def test_wiring_in_acomplete_stream(self):
        """Async stream also uses stream_connect_timeout (not hardcoded 5.0)."""
        import asyncio
        p = OllamaProvider(base_url="http://x:11434", stream_connect_timeout=11.0)
        fake_async = MagicMock()

        class _Ctx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def aiter_lines(self):
                for ln in [
                    json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop"}),
                ]:
                    yield ln

            @property
            def status_code(self):
                return 200

        fake_async.stream.return_value = _Ctx()
        p._transport.async_client = MagicMock(return_value=fake_async)

        async def _run():
            async for _ in p.acomplete_stream(CompletionRequest("llama3.2", [Message(Role.USER, "x")])):
                pass

        asyncio.run(_run())
        timeout = fake_async.stream.call_args.kwargs["timeout"]
        assert timeout.connect == 11.0
        assert timeout.read == p.stream_timeout


class TestOllamaAsyncStreamLazyClient:
    """Mirror of Anthropic's test_async_stream_uses_lazy_client."""

    def test_acomplete_stream_uses_get_async_client(self):
        """acomplete_stream must call _get_async_client() (lazy init),
        not self._transport._async_client (which is None until first use)."""
        import asyncio
        p = OllamaProvider(base_url="http://x:11434")
        assert p._transport._async_client is None  # sanity: lazy init not yet triggered

        fake_async = MagicMock()

        class _Ctx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def aiter_lines(self):
                for ln in [
                    json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop"}),
                ]:
                    yield ln

            @property
            def status_code(self):
                return 200

        fake_async.stream.return_value = _Ctx()
        p._transport.async_client = MagicMock(return_value=fake_async)

        async def _run():
            chunks = []
            async for chunk in p.acomplete_stream(CompletionRequest("llama3.2", [Message(Role.USER, "x")])):
                chunks.append(chunk)
            return chunks

        asyncio.run(_run())
        p._transport.async_client.assert_called()
        fake_async.stream.assert_called_once()


# ---------------------------------------------------------------------------
# _parse_stream_line is a pure parser (tool_calls is a return
# value, not an in-place side effect on a caller-owned list)
# ---------------------------------------------------------------------------


class TestParseStreamLinePure:
    """A refactor that forgets the tool-call accumulation is now a visible
    dropped return value, not a silent in-place mutation of a list the
    caller must read the docstring to discover."""

    def test_tool_calls_returned_not_mutated(self):
        line = json.dumps({
            "message": {
                "content": "hi",
                "tool_calls": [
                    {"id": "t1",
                     "function": {"name": "f", "arguments": {"a": 1}}},
                ],
            },
        })
        delta, finish_reason, usage, data, is_done, tcs = _parse_stream_line(
            "ollama", line,
        )
        assert delta == "hi"
        assert is_done is False
        assert finish_reason is None
        assert usage is None
        assert len(tcs) == 1
        assert tcs[0].name == "f"
        assert tcs[0].arguments == {"a": 1}

    def test_fresh_list_per_call(self):
        line = json.dumps({
            "message": {
                "content": "",
                "tool_calls": [{"id": "t1", "function": {"name": "f"}}],
            },
        })
        _, _, _, _, _, tcs1 = _parse_stream_line("ollama", line)
        _, _, _, _, _, tcs2 = _parse_stream_line("ollama", line)
        assert tcs1 is not tcs2
        assert [t.name for t in tcs1] == [t.name for t in tcs2] == ["f"]

    def test_no_tool_calls_returns_empty_list(self):
        line = json.dumps({"message": {"content": "just text"}})
        _, _, _, _, _, tcs = _parse_stream_line("ollama", line)
        assert tcs == []

    def test_provider_accumulates_returned_tool_calls(self):
        """End-to-end: the provider's own accumulator still collects the
        returned tool_calls across multiple lines."""
        p = OllamaProvider(base_url="http://x:11434")
        lines = [
            json.dumps({"message": {"content": "step1 "}}),
            json.dumps({"message": {"content": "", "tool_calls": [
                {"id": "a", "function": {"name": "tool_a", "arguments": {"x": 1}}},
            ]}}),
            json.dumps({"message": {"content": ""}, "done": True,
                        "done_reason": "stop"}),
        ]
        p._transport._client = MagicMock()
        p._transport._client.stream.return_value = _stream_response(lines)

        chunks = list(p.complete_stream(CompletionRequest("llama3.2", [Message(Role.USER, "hi")])))
        # The final chunk carries the accumulated tool_calls.
        final = chunks[-1]
        assert final.tool_calls, "tool_calls not accumulated on final chunk"
        assert final.tool_calls[0].name == "tool_a"
        assert final.final is True


# ---------------------------------------------------------------------------
# /api/tags 'models' field shape validation
# ---------------------------------------------------------------------------


class TestOllamaListModelsMalformedModels:
    """A null 'models' field (key present, value null) must raise a
    typed LLMKitProviderError, not crash the comprehension/loop with a raw
    TypeError."""

    def test_list_models_null_models_field(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(200, {"models": None})
        with pytest.raises(LLMKitProviderError, match="malformed 'models' field"):
            client.list_models()

    def test_list_models_wrong_type_models_field(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(200, {"models": "oops"})
        with pytest.raises(LLMKitProviderError, match="malformed 'models' field"):
            client.list_models()

    def test_list_models_full_null_models_field(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._models_full_cache = None  # force the /api/tags path
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(200, {"models": None})
        with pytest.raises(LLMKitProviderError, match="malformed 'models' field"):
            client.list_models_full()

    def test_list_models_missing_models_key_still_ok(self):
        """Key absent -> default [] (no behavior change)."""
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(200, {"other": 1})
        assert client.list_models() == []


class TestOllamaListModelsContract:
    """The base ``list_models`` contract is sorted +
    deduplicated; the Ollama override returned raw /api/tags names in
    server order with duplicates intact. Now it sorts and dedups."""

    def test_list_models_sorted_and_deduplicated(self):
        client = OllamaProvider(base_url="http://x:11434")
        client._transport._client = MagicMock()
        client._transport._client.get.return_value = _mock_response(200, {"models": [
            {"name": "zeta"},
            {"name": "alpha"},
            {"name": "alpha"},          # duplicate
            {"name": "mike"},
            {"name": "zeta"},           # duplicate
            {"model": "beta"},          # 'model' key, not 'name'
        ]})
        assert client.list_models() == ["alpha", "beta", "mike", "zeta"]


class TestOllamaShowConcurrency:
    """The /api/show fan-out concurrency was hardcoded to
    max_workers=3 and not configurable. Now a constructor kwarg with an
    OLLAMA_SHOW_CONCURRENCY env override and the 3 default."""

    def test_default_show_concurrency_is_three(self):
        client = OllamaProvider(base_url="http://x:11434")
        assert client._show_concurrency == 3

    def test_show_concurrency_kwarg(self):
        client = OllamaProvider(base_url="http://x:11434", show_concurrency=8)
        assert client._show_concurrency == 8

    def test_show_concurrency_one_is_serial(self):
        client = OllamaProvider(base_url="http://x:11434", show_concurrency=1)
        assert client._show_concurrency == 1

    def test_show_concurrency_env_override(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_SHOW_CONCURRENCY", "5")
        client = OllamaProvider(base_url="http://x:11434")
        assert client._show_concurrency == 5

    def test_show_concurrency_kwarg_beats_env(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_SHOW_CONCURRENCY", "5")
        client = OllamaProvider(base_url="http://x:11434", show_concurrency=2)
        assert client._show_concurrency == 2

    def test_show_concurrency_non_positive_raises(self):
        with pytest.raises(LLMKitConfigurationError, match="show_concurrency"):
            OllamaProvider(base_url="http://x:11434", show_concurrency=0)


def test_options_think_and_tool_choice_never_leak_into_options():
    # Top-level-mapped keys are extracted from options (the
    # seed/stop precedent): an options-borne twin would duplicate
    # or mis-nest them on the wire.
    from llmkit.providers.ollama.payload import _build_chat_payload
    payload = _build_chat_payload(
        "llava", [Message(Role.USER, "hi")], stream=False,
        options={"think": True, "tool_choice": "auto", "temperature": 0.5},
    )
    assert payload["options"]["temperature"] == 0.5
    assert "think" not in payload["options"]
    assert "tool_choice" not in payload["options"]
    # The documented pass-through face: with no first-class
    # reasoning/settings, the options-borne twins RIDE their
    # top-level fields instead of being dropped.
    payload_think = _build_chat_payload(
        "llava", [Message(Role.USER, "hi")], stream=False,
        options={"think": True},
    )
    assert "think" not in payload_think["options"]
    payload_tc = _build_chat_payload(
        "llava", [Message(Role.USER, "hi")], stream=False,
        options={"tool_choice": "auto"},
    )
    assert payload_tc["tool_choice"] == "auto"


def test_first_class_reasoning_wins_over_options_think():
    """The documented first-class-wins face: reasoning set + an
    options-borne think twin -> the twin is consumed (the
    first-class wire wins) and never leaks into options."""
    from llmkit.providers.ollama.payload import _build_chat_payload

    payload = _build_chat_payload(
        "llava", [Message(Role.USER, "hi")], stream=False,
        reasoning="on", options={"think": False},
    )
    assert payload["think"] is True
    assert "think" not in payload["options"]


def test_options_think_twin_refuses_a_non_bool():
    """The twin's dialect is bool: a non-bool twin refuses typed
    before anything rides the wire."""
    from llmkit import LLMKitRequestError
    from llmkit.providers.ollama.payload import _build_chat_payload

    with pytest.raises(LLMKitRequestError, match="must be a bool"):
        _build_chat_payload(
            "llava", [Message(Role.USER, "hi")], stream=False,
            options={"think": "yes"},
        )


def test_list_models_full_tags_transport_failure_lands_typed():
    """A transport failure on the /api/tags fetch lands the typed
    LLMKitError contract (the list_models/_fetch_show precedent):
    no raw httpx error escapes the listing path."""
    import httpx

    from llmkit.errors import LLMKitProviderError

    client = OllamaProvider(base_url="http://x:11434")
    client._transport.get = MagicMock(
        side_effect=httpx.ConnectError("no server"))
    with pytest.raises(LLMKitProviderError, match="ollama transport failed"):
        client.list_models_full()

def test_list_models_name_null_row_rides_model_field():
    """A {"name": null, "model": ...} row resolves its VALUE against
    both fields: dict.get only fills the default on an ABSENT key, so
    the m.get("name", m.get("model")) shape once handed a None into
    the sorted set (a raw TypeError) -- the truthy face decides."""
    client = OllamaProvider(base_url="http://x:11434")
    client._transport._client = MagicMock()
    client._transport._client.get.return_value = _mock_response(200, {
        "models": [{"name": None, "model": "llama3"}],
    })
    assert client.list_models() == ["llama3"]


def test_response_without_message_key_is_malformed_envelope():
    """A 200 with no ``message`` key is a malformed envelope: proxy
    truncation or protocol drift -- typed, never a None completion."""
    from llmkit.errors import LLMKitProviderError
    from llmkit.providers.ollama.convert import _ollama_response_to_chat

    with pytest.raises(LLMKitProviderError, match="no message key"):
        _ollama_response_to_chat("ollama", "llava", {"done": True})


def test_extract_tool_calls_degrades_bad_shapes():
    """A malformed tool_calls shape is bad provider data -- degrade to
    an empty list rather than crashing on iteration; a non-numeric
    arguments scalar survives under ``_raw`` (the caller sees it)."""
    from llmkit.providers.ollama.tool_calls import _extract_tool_calls

    assert _extract_tool_calls({"tool_calls": {"id": "x"}}) == []
    assert _extract_tool_calls({"tool_calls": "nope"}) == []
    # A truthy non-dict function is the same degrade: skipped.
    assert _extract_tool_calls(
        {"tool_calls": [{"id": "t", "function": "oops"}]}) == []
    tool_calls = _extract_tool_calls(
        {"tool_calls": [
            {"id": "t1", "function": {"name": "f", "arguments": 7}}]})
    assert len(tool_calls) == 1
    assert tool_calls[0].arguments.get("_raw") == 7


def test_extract_tool_calls_skips_are_observable(caplog):
    # The degrade stays a skip; it is no longer invisible: every
    # skipped shape names itself at debug level.
    import logging
    from llmkit.providers.ollama.tool_calls import _extract_tool_calls

    with caplog.at_level(logging.DEBUG,
                         logger="llmkit.providers.ollama.tool_calls"):
        _extract_tool_calls({"tool_calls": [5]})
        _extract_tool_calls({"tool_calls": [{"id": "t", "function": 7}]})
        _extract_tool_calls(
            {"tool_calls": [{"function": {"arguments": {}}}]})
        _extract_tool_calls({"tool_calls": [
            {"id": "t", "function": {"name": "", "arguments": {}}}]})
    msgs = [r.message for r in caplog.records]
    assert any("entry is int, not an object" in m for m in msgs)
    assert any("'function' is int" in m for m in msgs)
    assert any("carries no name" in m for m in msgs)


def test_stream_line_rejects_non_dict_message():
    """A stream line whose message is a scalar refuses typed -- the
    NDJSON wire is never silently degraded."""
    from llmkit.providers.ollama.payload import _parse_stream_line

    # Falsy garbage ("") refuses beside the truthy scalar: only the
    # absent key and JSON null tolerate to {}.
    for line in ('{"message": 5, "done": true}',
                 '{"message": "", "done": true}'):
        with pytest.raises(LLMKitProviderError, match="message"):
            _parse_stream_line("ollama", line)


def test_fetch_model_info_flight_lock_survives_a_failed_fetch():
    """The per-id flight lock is LONG-LIVED (the metadata seam's
    law): the holder never pops it in its finally -- a failed fetch
    leaves the lock registered and the NEXT call retries through
    the same lock, never a second lock around a still-waiting peer."""
    client = OllamaProvider(base_url="http://x:11434")
    client._transport.post = MagicMock(
        side_effect=RuntimeError("no server"))
    with pytest.raises(RuntimeError):
        client.fetch_model_info("llama3")
    first_lock = client._show_inflight["llama3"]
    # The retry rides the SAME lock object (identity, not just
    # presence): nothing was stored by the failed attempt, so the
    # second call re-enters the flight.
    with pytest.raises(RuntimeError):
        client.fetch_model_info("llama3")
    assert client._show_inflight["llama3"] is first_lock


def test_partial_listing_is_honest_but_never_cached():
    """A degraded listing (any /api/show failure omits that model,
    warning fired) returns its successes and SKIPS the cache write:
    the next call re-fetches, so an ollama hiccup costs one listing
    call, never a shortened list for the cache lifetime. A complete
    listing caches as before, and a cached hit serves without a
    new /api/tags round trip."""
    client = OllamaProvider(base_url="http://x:11434")

    class _WarnSpy:
        """Delegates everything to the real logger; the omit
        warnings land on an assertable list."""

        def __init__(self, inner):
            self._inner = inner
            self.warnings = []

        def warning(self, *args, **kwargs):
            self.warnings.append(args)
            return self._inner.warning(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    spy = _WarnSpy(client._log)
    client._log = spy

    calls = {"get": 0, "post": 0}
    flag = {"b_fails": True}

    def _get(url, **kw):
        calls["get"] += 1
        body = {"models": [{"name": "a"}, {"name": "b"}]}
        r = MagicMock()
        r.status_code = 200
        r.json.return_value = body
        r.text = json.dumps(body)
        r.content = r.text.encode()
        return r

    def _post(url, **kw):
        calls["post"] += 1
        name = kw["json"].get("name")
        r = MagicMock()
        r.status_code = 500 if (flag["b_fails"] and name == "b") else 200
        payload = {"model": name, "capabilities": ["completion"]}
        r.json.return_value = payload
        r.text = json.dumps(payload)
        r.content = r.text.encode()
        return r

    client._transport._client = MagicMock()
    client._transport._client.get.side_effect = _get
    client._transport._client.post.side_effect = _post

    # b's /api/show failing: the partial listing returns only a,
    # warns, and seeds NOTHING.
    first = client.list_models_full()
    assert [m.id for m in first] == ["a"]
    assert any("omitted" in str(w[0]) for w in spy.warnings)
    assert client._private_cached_models() is None

    # The hiccup is gone: the listing is complete and caches; the
    # re-fetch is observable (a second /api/tags round trip,
    # every model re-shown).
    flag["b_fails"] = False
    second = client.list_models_full()
    assert calls["get"] == 2
    assert calls["post"] == 4
    assert [m.id for m in second] == ["a", "b"]
    cached = client._private_cached_models()
    assert cached is not None and [m.id for m in cached] == ["a", "b"]

    # The complete listing now serves from the cache -- no third
    # /api/tags round trip.
    third = client.list_models_full()
    assert calls["get"] == 2
    assert [m.id for m in third] == ["a", "b"]


def test_tags_row_without_name_never_caches():
    """The tags stage rides the same law: a row without a name/string
    id is omitted WITH its warning, so a listing shortened at the
    walk (no /api/show failure involved) still re-fetches next call
    instead of seeding the cache."""
    client = OllamaProvider(base_url="http://x:11434")

    class _WarnSpy:
        def __init__(self, inner):
            self._inner = inner
            self.warnings = []

        def warning(self, *args, **kwargs):
            self.warnings.append(args)
            return self._inner.warning(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    spy = _WarnSpy(client._log)
    client._log = spy

    gets = {"n": 0}

    def _get_nameless(url, **kw):
        gets["n"] += 1
        body = {"models": [{"name": "a"}, {"no": "name"}]}
        r = MagicMock()
        r.status_code = 200
        r.json.return_value = body
        r.text = json.dumps(body)
        r.content = r.text.encode()
        return r

    def _post(url, **kw):
        name = kw["json"].get("name")
        r = MagicMock()
        r.status_code = 200
        payload = {"model": name, "capabilities": ["completion"]}
        r.json.return_value = payload
        r.text = json.dumps(payload)
        r.content = r.text.encode()
        return r

    client._transport._client = MagicMock()
    client._transport._client.get.side_effect = _get_nameless
    client._transport._client.post.side_effect = _post

    # The walk drops the nameless row: the listing returns a only,
    # warns, and seeds NOTHING (the silent-drop face is gone).
    first = client.list_models_full()
    assert [m.id for m in first] == ["a"]
    assert any("omitted" in str(w[0]) for w in spy.warnings)
    assert client._private_cached_models() is None

    # The complete face (every row nameable) caches as before.
    def _get_complete(url, **kw):
        gets["n"] += 1
        body = {"models": [{"name": "a"}, {"name": "b"}]}
        r = MagicMock()
        r.status_code = 200
        r.json.return_value = body
        r.text = json.dumps(body)
        r.content = r.text.encode()
        return r

    client._transport._client.get.side_effect = _get_complete
    second = client.list_models_full()
    assert [m.id for m in second] == ["a", "b"]
    assert client._private_cached_models() is not None


def test_show_translate_malformed_row_omits_not_aborts():
    """A malformed /api/show envelope (a typed translate refusal --
    an LLMKitProviderError family face, outside the legacy
    ValueError/KeyError/TypeError trio) rides the same row-local
    omission law: the row warns and drops, the listing survives
    (never aborted by one bad row)."""
    client = OllamaProvider(base_url="http://x:11434")

    class _WarnSpy:
        def __init__(self, inner):
            self._inner = inner
            self.warnings = []

        def warning(self, *args, **kwargs):
            self.warnings.append(args)
            return self._inner.warning(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    spy = _WarnSpy(client._log)
    client._log = spy

    def _get(url, **kw):
        body = {"models": [{"name": "a"}, {"name": "bad"}]}
        r = MagicMock()
        r.status_code = 200
        r.json.return_value = body
        r.text = json.dumps(body)
        r.content = r.text.encode()
        return r

    def _post(url, **kw):
        name = kw["json"].get("name")
        r = MagicMock()
        r.status_code = 200
        if name == "bad":
            # A malformed envelope: a present-but-non-string model
            # field survives setdefault and trips the translator's
            # typed refusal.
            payload = {"model": 5, "capabilities": ["completion"]}
        else:
            payload = {"model": name, "capabilities": ["completion"]}
        r.json.return_value = payload
        r.text = json.dumps(payload)
        r.content = r.text.encode()
        return r

    client._transport._client = MagicMock()
    client._transport._client.get.side_effect = _get
    client._transport._client.post.side_effect = _post

    listing = client.list_models_full()
    assert [m.id for m in listing] == ["a"]
    assert any(
        "skipping ollama model" in str(w[0]) for w in spy.warnings)
