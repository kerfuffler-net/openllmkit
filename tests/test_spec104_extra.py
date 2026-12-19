"""Additional spec 104 tests: streaming, async, edge cases, and provider-specific
behaviors not covered by test_spec104.py.

Covers:
- Streaming with seed/stop (all 4 providers)
- Extended usage in streaming responses (all 4 providers)
- Async complete/stream with seed/stop
- Gemini options-vs-first-class stop precedence
- OpenAI streaming with reasoning_tokens in final chunk
- Anthropic streaming with cached_input_tokens
- Mock streaming with seed/stop on CallRecord
- Client complete_stream with seed/stop passthrough
"""

from llmkit.request import CompletionRequest
import json
import pytest
from unittest.mock import MagicMock, AsyncMock

from llmkit import Message, Role
from llmkit.types import TokenUsage


# -- Helpers (mirror the patterns from per-provider test files) --------------

def _mock_response(status: int = 200, json_payload: dict | None = None):
    r = MagicMock()
    r.status_code = status
    r.json.return_value = json_payload or {}
    r.text = json.dumps(json_payload or {})
    return r


def _stream_response(lines: list[str]) -> MagicMock:
    cm = MagicMock()
    cm.__enter__.return_value.iter_lines.return_value = iter(lines)
    cm.__enter__.return_value.status_code = 200
    cm.__enter__.return_value.read = MagicMock()
    return cm


def _async_stream_response(lines: list[str]) -> MagicMock:
    cm = MagicMock()
    cm.__aenter__.return_value.status_code = 200
    cm.__aenter__.return_value.aread = AsyncMock()
    async def _aiter():
        for line in lines:
            yield line
    cm.__aenter__.return_value.aiter_lines = _aiter
    return cm


def _sse_lines(events: list[tuple[str, dict]]) -> list[str]:
    lines: list[str] = []
    for event_type, data in events:
        lines.append(f"event: {event_type}")
        lines.append(f"data: {json.dumps(data)}")
        lines.append("")
    return lines


def _gemini_sse_lines(events: list[dict]) -> list[str]:
    lines: list[str] = []
    for data in events:
        lines.append(f"data: {json.dumps(data)}")
        lines.append("")
    return lines


def _oai_framed(frames: list[str]) -> list[str]:
    """OpenAI bare data frames -> pump-framed lines (a blank dispatch
    line after each frame; the framing rides stream_pump)."""
    return [sep for line in frames for sep in (line, "")]


# -- Anthropic streaming with seed/stop + extended usage ---------------------

class TestAnthropicStreamingSeedStop:
    def _provider(self):
        from llmkit.providers.anthropic import AnthropicProvider
        p = AnthropicProvider(api_key="test-key")
        p._transport._client = MagicMock()
        return p

    def test_stop_in_streaming_payload(self):
        """Anthropic complete_stream puts stop_sequences in the payload."""
        p = self._provider()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {"type": "message_start"}),
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
            ("content_block_stop", {"index": 0}),
            ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"input_tokens": 3, "output_tokens": 2}}),
            ("message_stop", {"type": "message_stop"}),
        ]))
        list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")], stop=["END"])))
        call = p._transport._client.stream.call_args
        payload = call.kwargs.get("json") or call.args[2]
        assert payload["stop_sequences"] == ["END"]

    def test_seed_raises_in_streaming(self):
        """Anthropic complete_stream raises LLMKitNotSupportedError for seed."""
        from llmkit.errors import LLMKitNotSupportedError
        p = self._provider()
        with pytest.raises(LLMKitNotSupportedError):
            list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")], seed=42)))

    def test_streaming_extended_usage_cached_tokens(self):
        """Anthropic streaming final chunk carries cached_input_tokens."""
        p = self._provider()
        p._transport._client.stream.return_value = _stream_response(_sse_lines([
            ("message_start", {"type": "message_start"}),
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
            ("content_block_stop", {"index": 0}),
            ("message_delta", {
                "delta": {"stop_reason": "end_turn"},
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cache_read_input_tokens": 3,
                    "cache_creation_input_tokens": 2,
                },
            }),
            ("message_stop", {"type": "message_stop"}),
        ]))
        chunks = list(p.complete_stream(CompletionRequest("claude-sonnet-4-5", [Message(Role.USER, "hi")])))
        final = chunks[-1]
        assert final.usage["cached_input_tokens"] == 3
        assert final.usage["cache_creation_input_tokens"] == 2
        assert final.usage["reasoning_tokens"] is None


# -- OpenAI streaming with seed/stop + extended usage -----------------------

class TestOpenAIStreamingSeedStop:
    def _provider(self):
        from llmkit.providers.openai import OpenAIProvider
        p = OpenAIProvider(api_key="test-key")
        p._transport._client = MagicMock()
        return p

    def test_seed_in_streaming_payload(self):
        """OpenAI complete_stream puts seed in the payload."""
        p = self._provider()
        p._transport._client.stream.return_value = _stream_response(
            _oai_framed([
            'data: {"choices": [{"delta": {"content": "hi"}}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            'data: [DONE]',
        ]))
        list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")], seed=42)))
        call = p._transport._client.stream.call_args
        payload = call.kwargs.get("json") or call.args[2]
        assert payload["seed"] == 42

    def test_stop_in_streaming_payload(self):
        """OpenAI complete_stream puts stop in the payload."""
        p = self._provider()
        p._transport._client.stream.return_value = _stream_response(
            _oai_framed([
            'data: {"choices": [{"delta": {"content": "hi"}}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            'data: [DONE]',
        ]))
        list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")], stop=["END"])))
        call = p._transport._client.stream.call_args
        payload = call.kwargs.get("json") or call.args[2]
        assert payload["stop"] == ["END"]

    def test_streaming_extended_usage_reasoning_tokens(self):
        """OpenAI streaming final chunk carries reasoning_tokens."""
        p = self._provider()
        p._transport._client.stream.return_value = _stream_response(
            _oai_framed([
            'data: {"choices": [{"delta": {"content": "hi"}}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 50, "completion_tokens_details": {"reasoning_tokens": 20}}}',
            'data: [DONE]',
        ]))
        chunks = list(p.complete_stream(CompletionRequest("o3-mini", [Message(Role.USER, "hi")])))
        final = chunks[-1]
        assert final.usage["reasoning_tokens"] == 20
        assert final.usage["cached_input_tokens"] is None

    def test_seed_stop_override_options_in_streaming(self):
        """First-class seed/stop override options in streaming too."""
        p = self._provider()
        p._transport._client.stream.return_value = _stream_response(
            _oai_framed([
            'data: {"choices": [{"delta": {"content": "hi"}}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            'data: [DONE]',
        ]))
        list(p.complete_stream(CompletionRequest("gpt-4o", [Message(Role.USER, "hi")],
             options={"seed": 99, "stop": ["OLD"]}, seed=42, stop=["NEW"])))
        call = p._transport._client.stream.call_args
        payload = call.kwargs.get("json") or call.args[2]
        assert payload["seed"] == 42
        assert payload["stop"] == ["NEW"]


# -- Ollama streaming with seed/stop ---------------------------------------

class TestOllamaStreamingSeedStop:
    def _provider(self):
        from llmkit.providers.ollama import OllamaProvider
        p = OllamaProvider(base_url="http://x:11434")
        p._transport._client = MagicMock()
        return p

    def test_seed_in_streaming_payload(self):
        """Ollama complete_stream puts seed inside options."""
        p = self._provider()
        p._transport._client.stream.return_value = _stream_response([
            json.dumps({"message": {"content": "hi"}, "done": True, "done_reason": "stop",
                        "prompt_eval_count": 3, "eval_count": 2}),
        ])
        list(p.complete_stream(CompletionRequest("llama3", [Message(Role.USER, "hi")], seed=42)))
        call = p._transport._client.stream.call_args
        payload = call.kwargs.get("json") or call.args[2]
        assert payload["options"]["seed"] == 42

    def test_stop_in_streaming_payload(self):
        """Ollama complete_stream puts stop inside options."""
        p = self._provider()
        p._transport._client.stream.return_value = _stream_response([
            json.dumps({"message": {"content": "hi"}, "done": True, "done_reason": "stop",
                        "prompt_eval_count": 3, "eval_count": 2}),
        ])
        list(p.complete_stream(CompletionRequest("llama3", [Message(Role.USER, "hi")], stop=["END"])))
        call = p._transport._client.stream.call_args
        payload = call.kwargs.get("json") or call.args[2]
        assert payload["options"]["stop"] == ["END"]


# -- Gemini streaming with seed/stop + extended usage -----------------------

class TestGeminiStreamingSeedStop:
    def _provider(self):
        from llmkit.providers.gemini import GeminiProvider
        p = GeminiProvider(api_key="test-key")
        p._transport._client = MagicMock()
        return p

    def test_seed_in_streaming_payload(self):
        """Gemini complete_stream puts seed in generationConfig."""
        p = self._provider()
        p._transport._client.stream.return_value = _stream_response(_gemini_sse_lines([
            {"candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2}},
        ]))
        list(p.complete_stream(CompletionRequest("gemini-2.5-flash", [Message(Role.USER, "hi")], seed=42)))
        call = p._transport._client.stream.call_args
        payload = call.kwargs.get("json") or call.args[2]
        gc = payload.get("generationConfig", {})
        assert gc["seed"] == 42

    def test_stop_in_streaming_payload(self):
        """Gemini complete_stream puts stopSequences in generationConfig."""
        p = self._provider()
        p._transport._client.stream.return_value = _stream_response(_gemini_sse_lines([
            {"candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2}},
        ]))
        list(p.complete_stream(CompletionRequest("gemini-2.5-flash", [Message(Role.USER, "hi")], stop=["END"])))
        call = p._transport._client.stream.call_args
        payload = call.kwargs.get("json") or call.args[2]
        gc = payload.get("generationConfig", {})
        assert gc["stopSequences"] == ["END"]

    def test_streaming_extended_usage_thoughts(self):
        """Gemini streaming final chunk: output = candidates + thoughts (D1)."""
        p = self._provider()
        p._transport._client.stream.return_value = _stream_response(_gemini_sse_lines([
            {"candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 8}},
        ]))
        chunks = list(p.complete_stream(CompletionRequest("gemini-2.5-flash", [Message(Role.USER, "hi")])))
        final = chunks[-1]
        assert final.usage["output_tokens"] == 13
        assert final.usage["reasoning_tokens"] == 8

    def test_first_class_stop_overrides_options_stop(self):
        """First-class stop takes precedence over options['stop'] for Gemini.

        Gemini has 'stop' -> 'stopSequences' in _OPT_MAP. When both
        first-class stop and options['stop'] are set, first-class wins
        and stopSequences should not be doubled.
        """
        from llmkit.providers.gemini.convert import _build_chat_payload

        payload = _build_chat_payload(
            "gemini-2.5-flash", [Message(Role.USER, "hi")],
            stream=True,
            options={"stop": ["OLD"]},
            stop=["NEW"],
        )
        gc = payload.get("generationConfig", {})
        assert gc["stopSequences"] == ["NEW"]
        # Should not be duplicated or appear twice
        assert gc["stopSequences"].count("NEW") == 1
        assert "OLD" not in gc["stopSequences"]


# -- Mock streaming with seed/stop ------------------------------------------

class TestMockStreamingSeedStop:
    def test_mock_stream_call_record_seed(self, mock_config):
        from llmkit.providers.mock import MockLLMProvider
        from llmkit import LLMClient

        provider = MockLLMProvider()
        client = LLMClient(config=mock_config)
        client.swap_provider("mock", provider)
        list(client.complete_stream([Message(Role.USER, "hi")], seed=42))
        assert provider.calls[-1].seed == 42

    def test_mock_stream_call_record_stop(self, mock_config):
        from llmkit.providers.mock import MockLLMProvider
        from llmkit import LLMClient

        provider = MockLLMProvider()
        client = LLMClient(config=mock_config)
        client.swap_provider("mock", provider)
        list(client.complete_stream([Message(Role.USER, "hi")], stop=["END"]))
        assert provider.calls[-1].stop == ["END"]


# -- Client complete_stream passthrough -------------------------------------

class TestClientStreamPassthrough:
    """Verify LLMClient.complete_stream() passes seed/stop to provider."""

    def test_client_stream_seed_passthrough(self, mock_config):
        from llmkit.providers.mock import MockLLMProvider
        from llmkit import LLMClient

        provider = MockLLMProvider()
        client = LLMClient(config=mock_config)
        client.swap_provider("mock", provider)
        list(client.complete_stream([Message(Role.USER, "hi")], seed=99))
        assert provider.calls[-1].seed == 99

    def test_client_stream_stop_passthrough(self, mock_config):
        from llmkit.providers.mock import MockLLMProvider
        from llmkit import LLMClient

        provider = MockLLMProvider()
        client = LLMClient(config=mock_config)
        client.swap_provider("mock", provider)
        list(client.complete_stream([Message(Role.USER, "hi")], stop=["STOP"]))
        assert provider.calls[-1].stop == ["STOP"]

    def test_client_stream_seed_stop_together(self, mock_config):
        from llmkit.providers.mock import MockLLMProvider
        from llmkit import LLMClient

        provider = MockLLMProvider()
        client = LLMClient(config=mock_config)
        client.swap_provider("mock", provider)
        list(client.complete_stream([Message(Role.USER, "hi")], seed=7, stop=["X"]))
        call = provider.calls[-1]
        assert call.seed == 7
        assert call.stop == ["X"]


# -- Async complete with seed/stop ------------------------------------------

class TestAsyncSeedStop:
    """Verify async methods accept and pass seed/stop."""

    @pytest.mark.asyncio
    async def test_async_complete_seed_stop(self, mock_config):
        from llmkit.providers.mock import MockLLMProvider
        from llmkit import AsyncLLMClient

        provider = MockLLMProvider()
        client = AsyncLLMClient(config=mock_config)
        client.swap_provider("mock", provider)
        await client.acomplete([Message(Role.USER, "hi")], seed=42, stop=["END"])
        call = provider.calls[-1]
        assert call.seed == 42
        assert call.stop == ["END"]

    @pytest.mark.asyncio
    async def test_async_stream_seed_stop(self, mock_config):
        from llmkit.providers.mock import MockLLMProvider
        from llmkit import AsyncLLMClient

        provider = MockLLMProvider()
        client = AsyncLLMClient(config=mock_config)
        client.swap_provider("mock", provider)
        chunks = []
        async for chunk in client.acomplete_stream([Message(Role.USER, "hi")], seed=42, stop=["END"]):
            chunks.append(chunk)
        call = provider.calls[-1]
        assert call.seed == 42
        assert call.stop == ["END"]


# -- Extended usage edge cases ----------------------------------------------

class TestExtendedUsageEdgeCases:
    """Edge cases for extended usage fields."""

    def test_anthropic_usage_partial_cache_fields(self):
        """Anthropic response with only cache_read, no cache_creation."""
        from llmkit.providers.anthropic.convert import _anthropic_response_to_chat

        data = {
            "content": [{"type": "text", "text": "hi"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_input_tokens": 7,
            },
        }
        resp = _anthropic_response_to_chat("anthropic", "claude-sonnet-4-5", data)
        assert resp.usage["cached_input_tokens"] == 7
        assert resp.usage["cache_creation_input_tokens"] is None

    def test_openai_usage_no_completion_details(self):
        """OpenAI response without completion_tokens_details."""
        from llmkit.providers.openai.convert import _openai_response_to_chat

        data = {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        resp = _openai_response_to_chat("openai", "gpt-4o", data)
        assert resp.usage["reasoning_tokens"] is None

    def test_gemini_usage_no_thoughts(self):
        """Gemini response without thoughtsTokenCount."""
        from llmkit.providers.gemini.parse import _parse_response

        data = {
            "candidates": [{
                "content": {"parts": [{"text": "hi"}]},
                "finishReason": "STOP",
            }],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2},
        }
        resp = _parse_response("gemini", "gemini-2.5-flash", data)
        assert resp.usage["reasoning_tokens"] is None

    def test_token_usage_extended_all_none(self):
        """TokenUsage with all-None extended fields stays at 0."""
        usage = TokenUsage()
        usage = usage.accumulated("gpt-4o", {
            "input_tokens": 10,
            "output_tokens": 5,
            "reasoning_tokens": None,
            "cached_input_tokens": None,
            "cache_creation_input_tokens": None,
        }, cost=None)
        assert usage.reasoning_tokens == 0
        assert usage.cached_input_tokens == 0
        assert usage.cache_creation_input_tokens == 0
        assert usage.input_tokens == 10
        assert usage.output_tokens == 5

    def test_token_usage_mixed_providers(self):
        """TokenUsage accumulates extended fields from mixed providers."""
        usage = TokenUsage()
        # OpenAI call with reasoning_tokens
        usage = usage.accumulated("o3-mini", {
            "input_tokens": 100, "output_tokens": 50,
            "reasoning_tokens": 20,
            "cached_input_tokens": None,
            "cache_creation_input_tokens": None,
        }, cost=None)
        # Anthropic call with cached_input_tokens
        usage = usage.accumulated("claude-sonnet-4-5", {
            "input_tokens": 200, "output_tokens": 100,
            "reasoning_tokens": None,
            "cached_input_tokens": 50,
            "cache_creation_input_tokens": 10,
        }, cost=None)
        # Gemini call (D1: thoughts ride reasoning_tokens)
        usage = usage.accumulated("gemini-2.5-flash", {
            "input_tokens": 50, "output_tokens": 30,
            "reasoning_tokens": 15,
            "cached_input_tokens": None,
            "cache_creation_input_tokens": None,
        }, cost=None)
        assert usage.reasoning_tokens == 35
        assert usage.cached_input_tokens == 50
        assert usage.cache_creation_input_tokens == 10
        assert usage.input_tokens == 350
        assert usage.output_tokens == 180


# -- Seed/stop with None and empty values -----------------------------------

class TestSeedStopEdgeCases:
    """Edge cases for seed and stop parameters."""

    def test_stop_empty_list_included(self):
        """stop=[] is sent as-is (empty list is not None, so the guard
        passes). The name matches the assertion below.
        The accompanying
        docstring documents the design rationale (empty list is
        left-suppressed vs. intentionally passed through)."""
        from llmkit.providers.openai.convert import _build_payload

        payload = _build_payload(
            "gpt-4o", [Message(Role.USER, "hi")],
            stream=False, stop=[],
        )
        # Empty stop list should not appear in payload.
        # This matches the "if stop is not None" guard — but an empty
        # list is not None, so it WILL appear. This test documents
        # the current behavior: stop=[] sends an empty stop list.
        # If we want to suppress empty lists, we'd need
        # "if stop is not None and stop:" — but that's a design
        # decision. For now, document the behavior.
        assert payload.get("stop") == []

    def test_seed_zero_is_valid(self):
        """seed=0 is a valid value (not None, not falsy-gated)."""
        from llmkit.providers.openai.convert import _build_payload

        payload = _build_payload(
            "gpt-4o", [Message(Role.USER, "hi")],
            stream=False, seed=0,
        )
        assert payload["seed"] == 0

    def test_stop_single_element(self):
        """stop with a single string works."""
        from llmkit.providers.anthropic.convert import _build_chat_payload

        payload = _build_chat_payload(
            "claude-sonnet-4-5", [Message(Role.USER, "hi")],
            stop=["STOP"],
        )
        assert payload["stop_sequences"] == ["STOP"]

    def test_seed_negative(self):
        """seed with a negative value is passed through (provider may reject)."""
        from llmkit.providers.openai.convert import _build_payload

        payload = _build_payload(
            "gpt-4o", [Message(Role.USER, "hi")],
            stream=False, seed=-1,
        )
        assert payload["seed"] == -1

    def test_stop_none_does_not_override_options_stop(self):
        """When first-class stop=None, options['stop'] survives."""
        from llmkit.providers.openai.convert import _build_payload

        payload = _build_payload(
            "gpt-4o", [Message(Role.USER, "hi")],
            stream=False,
            options={"stop": ["FROM_OPTS"]},
            stop=None,
        )
        assert payload["stop"] == ["FROM_OPTS"]

    def test_seed_none_does_not_override_options_seed(self):
        """When first-class seed=None, options['seed'] survives."""
        from llmkit.providers.openai.convert import _build_payload

        payload = _build_payload(
            "gpt-4o", [Message(Role.USER, "hi")],
            stream=False,
            options={"seed": 123},
            seed=None,
        )
        assert payload["seed"] == 123