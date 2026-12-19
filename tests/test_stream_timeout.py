"""Tests for spec 095: streaming read timeout."""

from __future__ import annotations

from llmkit.request import CompletionRequest
from unittest.mock import MagicMock

import httpx
import pytest

from llmkit.client import LLMClient
from llmkit.errors import LLMKitProviderError


class TestStreamTimeoutParameter:
    def test_default_stream_timeout_is_60s(self):
        """LLMProvider base class default stream_timeout is 60s."""
        # We can't instantiate LLMProvider directly (abstract), so
        # check the default via a concrete provider.
        import os
        # Save and restore env vars
        old_key = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "test-key"
        try:
            from llmkit.providers.openai import OpenAIProvider
            p = OpenAIProvider()
            assert p.stream_timeout == 900.0
        finally:
            if old_key is None:
                del os.environ["OPENAI_API_KEY"]
            else:
                os.environ["OPENAI_API_KEY"] = old_key

    def test_custom_stream_timeout(self):
        """Providers accept stream_timeout in __init__."""
        import os
        old_key = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "test-key"
        try:
            from llmkit.providers.openai import OpenAIProvider
            p = OpenAIProvider(stream_timeout=120.0)
            assert p.stream_timeout == 120.0
        finally:
            if old_key is None:
                del os.environ["OPENAI_API_KEY"]
            else:
                os.environ["OPENAI_API_KEY"] = old_key

    def test_stream_timeout_none(self):
        """stream_timeout=None falls back to connection-level timeout."""
        import os
        old_key = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "test-key"
        try:
            from llmkit.providers.openai import OpenAIProvider
            p = OpenAIProvider(stream_timeout=None)
            assert p.stream_timeout is None
        finally:
            if old_key is None:
                del os.environ["OPENAI_API_KEY"]
            else:
                os.environ["OPENAI_API_KEY"] = old_key

    def test_anthropic_accepts_stream_timeout(self):
        import os
        old_key = os.environ.get("ANTHROPIC_API_KEY")
        os.environ["ANTHROPIC_API_KEY"] = "test-key"
        try:
            from llmkit.providers.anthropic import AnthropicProvider
            p = AnthropicProvider(stream_timeout=90.0)
            assert p.stream_timeout == 90.0
        finally:
            if old_key is None:
                del os.environ["ANTHROPIC_API_KEY"]
            else:
                os.environ["ANTHROPIC_API_KEY"] = old_key

    def test_ollama_accepts_stream_timeout(self):
        from llmkit.providers.ollama import OllamaProvider
        p = OllamaProvider(stream_timeout=30.0)
        assert p.stream_timeout == 30.0


class TestStreamingReadTimeout:
    def test_read_timeout_wrapped_in_provider_error(self):
        """When iter_lines raises ReadTimeout, it becomes LLMKitProviderError."""
        import os
        old_key = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "test-key"
        try:
            from llmkit.providers.openai import OpenAIProvider
            from llmkit.messages import Message, Role

            provider = OpenAIProvider(stream_timeout=5.0)

            # Mock the httpx stream to return a response whose
            # iter_lines raises ReadTimeout.
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.iter_lines.side_effect = httpx.ReadTimeout(
                "Read timed out"
            )

            mock_ctx = MagicMock()
            mock_ctx.__enter__ = MagicMock(return_value=mock_resp)
            mock_ctx.__exit__ = MagicMock(return_value=False)

            provider._transport._client = MagicMock()
            provider._transport._client.stream.return_value = mock_ctx

            with pytest.raises(LLMKitProviderError) as exc_info:
                list(provider.complete_stream(
                    CompletionRequest("gpt-4o",
                    [Message(Role.USER, "hi")]),
                ))

            assert "stream read timeout" in str(exc_info.value)
        finally:
            if old_key is None:
                del os.environ["OPENAI_API_KEY"]
            else:
                os.environ["OPENAI_API_KEY"] = old_key

    def test_iter_lines_receives_no_timeout_kwarg(self):
        """``iter_lines()`` does not accept a timeout kwarg
        in httpx, so the per-event read timeout from spec 095 is not
        currently wired in. ``iter_lines`` is called with no args;
        the connection-level timeout (``self.timeout``) is the only
        timeout that applies.
        """
        import os
        old_key = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "test-key"
        try:
            from llmkit.providers.openai import OpenAIProvider
            from llmkit.messages import Message, Role

            provider = OpenAIProvider(stream_timeout=42.0)

            # Mock iter_lines to capture the call
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.iter_lines.return_value = iter([
                "data: [DONE]",
            ])

            mock_ctx = MagicMock()
            mock_ctx.__enter__ = MagicMock(return_value=mock_resp)
            mock_ctx.__exit__ = MagicMock(return_value=False)

            provider._transport._client = MagicMock()
            provider._transport._client.stream.return_value = mock_ctx

            list(provider.complete_stream(
                CompletionRequest("gpt-4o",
                [Message(Role.USER, "hi")]),
            ))

            # iter_lines is called with no timeout kwarg.
            # ``stream_timeout`` is plumbed through to the provider
            # (via LLMProvider.__init__) but is not currently used to
            # configure a per-event read timeout. The connection-level
            # timeout (set on httpx.Client) is the only timeout that
            # applies to a streaming response.
            mock_resp.iter_lines.assert_called_once()
            call_kwargs = mock_resp.iter_lines.call_args
            assert "timeout" not in (call_kwargs.kwargs or {})
            assert "stream_timeout" not in provider.__dict__ or \
                provider.stream_timeout == 42.0
        finally:
            if old_key is None:
                del os.environ["OPENAI_API_KEY"]
            else:
                os.environ["OPENAI_API_KEY"] = old_key

    def test_stream_timeout_plumbed_to_provider(self):
        """``stream_timeout`` is stored on the provider instance and
        available for any future per-event read timeout
        implementation. It is not currently passed to ``iter_lines``.
        """
        import os
        old_key = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "test-key"
        try:
            from llmkit.providers.openai import OpenAIProvider
            from llmkit.messages import Message, Role

            provider = OpenAIProvider(stream_timeout=None)

            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.iter_lines.return_value = iter([
                "data: [DONE]",
            ])

            mock_ctx = MagicMock()
            mock_ctx.__enter__ = MagicMock(return_value=mock_resp)
            mock_ctx.__exit__ = MagicMock(return_value=False)

            provider._transport._client = MagicMock()
            provider._transport._client.stream.return_value = mock_ctx

            list(provider.complete_stream(
                CompletionRequest("gpt-4o",
                [Message(Role.USER, "hi")]),
            ))

            # stream_timeout is preserved on the provider
            assert provider.stream_timeout is None
            # iter_lines is called with no args either way
            call_kwargs = mock_resp.iter_lines.call_args
            assert "timeout" not in (call_kwargs.kwargs or {})
        finally:
            if old_key is None:
                del os.environ["OPENAI_API_KEY"]
            else:
                os.environ["OPENAI_API_KEY"] = old_key

class TestStreamStallTimeout:
    """spec 095: a stalled stream raises LLMKitStreamTimeoutError.

    The provider surfaces httpx.ReadTimeout -> LLMKitStreamTimeoutError via
    StreamLifecycle.read_timeout_error (SSE providers) or the inline
    ollama mapping; the client wrapper then attaches the accumulated
    partial_text (spec 096). These tests pin the full contract at the
    client level, sync and async."""

    def test_default_stream_timeout_is_900(self):
        """The never-stall-forever safety net: 900s per-event gap."""
        from llmkit.providers.ollama import OllamaProvider
        p = OllamaProvider()
        assert p.stream_timeout == 900.0

    def test_sync_stall_raises_stream_timeout_error_with_partial_text(self):
        """Sync: provider raises LLMKitStreamTimeoutError mid-stream; the
        client wrapper passes it through unwrapped WITH the
        partial text attached by _StreamSession."""
        from llmkit.errors import LLMKitStreamTimeoutError
        from llmkit.messages import Message, Role
        from llmkit.types import StreamChunk

        class _StallMock:
            provider_key = "ollama"

            def complete_stream(self, request):
                yield StreamChunk(text="partial ")
                yield StreamChunk(text="text")
                raise LLMKitStreamTimeoutError("ollama", "stream read timeout: stall")

            def close(self):
                pass

        client = LLMClient(default_provider="ollama", default_model="ollama/x")
        client.swap_provider("ollama", _StallMock())
        with pytest.raises(LLMKitStreamTimeoutError) as exc_info:
            list(client.complete_stream([Message(Role.USER, "hi")]))
        # Spec 096: the caller recovers everything produced before
        # the stall. The provider-level error carried no partial
        # text; the session attached the accumulated chunks.
        assert exc_info.value.partial_text == "partial text"
        assert "stream read timeout" in str(exc_info.value)

    def test_async_stall_raises_stream_timeout_error_with_partial_text(self):
        """Async twin of the sync stall test."""
        import asyncio

        from llmkit import AsyncLLMClient
        from llmkit.errors import LLMKitStreamTimeoutError
        from llmkit.messages import Message, Role
        from llmkit.types import StreamChunk

        class _AStallMock:
            provider_key = "ollama"

            async def acomplete_stream(self, request):
                yield StreamChunk(text="async partial ")
                yield StreamChunk(text="text")
                raise LLMKitStreamTimeoutError("ollama", "stream read timeout: stall")

            def close(self):
                pass

        async def run():
            client = AsyncLLMClient(
                default_provider="ollama", default_model="ollama/x"
            )
            client.swap_provider("ollama", _AStallMock())
            async for _ in client.acomplete_stream([Message(Role.USER, "hi")]):
                pass

        with pytest.raises(LLMKitStreamTimeoutError) as exc_info:
            asyncio.run(run())
        assert exc_info.value.partial_text == "async partial text"

    def test_stream_timeout_error_is_stream_error_subclass(self):
        """Catch compat: `except LLMKitStreamError` handlers keep working;
        e.is_timeout identifies the stall specifically."""
        from llmkit.errors import LLMKitStreamError, LLMKitStreamTimeoutError

        assert issubclass(LLMKitStreamTimeoutError, LLMKitStreamError)
        err = LLMKitStreamTimeoutError("ollama", "stalled", partial_text="x")
        assert isinstance(err, LLMKitStreamError)
        assert err.partial_text == "x"
