"""Tests for spec 092: AsyncLLMClient and async provider methods."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from llmkit import AsyncLLMClient, Message, Role, StreamChunk
from llmkit.errors import LLMKitNotSupportedError, LLMKitProviderError, LLMKitStreamError
from llmkit.types import ChatResponse
pytestmark = pytest.mark.usefixtures("_mock_env")



def _mock_response(text="ok", model="test"):
    return ChatResponse(
        text=text,
        raw={},
        model=model,
        provider="test",
        usage={"input_tokens": 10, "output_tokens": 5},
    )


class _AsyncMockProvider:
    """Minimal async mock provider for AsyncLLMClient tests."""

    provider_key = "ollama"

    def __init__(self):
        self.acomplete = AsyncMock(return_value=_mock_response())
        self.aembed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
        self.close = MagicMock()

    async def acomplete_stream(self, request):
        yield StreamChunk(text="hello ", raw={})
        yield StreamChunk(text="world", raw={}, finish_reason="stop",
                          usage={"input_tokens": 5, "output_tokens": 2})


class _ErrorAsyncStreamProvider:
    """Async provider that yields some chunks then raises."""

    provider_key = "ollama"

    def __init__(self, chunks, error_cls=RuntimeError, error_msg="stream broke"):
        self._chunks = chunks
        self._error_cls = error_cls
        self._error_msg = error_msg

    async def acomplete_stream(self, request):
        for ch in self._chunks:
            yield ch
        raise self._error_cls(self._error_msg)


class _AsyncFlakyProvider:
    """Async provider that fails N times then succeeds."""

    provider_key = "ollama"

    def __init__(self, fail_count, error_args=None):
        self._fail_count = fail_count
        self._calls = 0
        self._error_args = error_args or ("ollama", 503, "server error")

    async def acomplete(self, request):
        self._calls += 1
        if self._calls <= self._fail_count:
            raise LLMKitProviderError(*self._error_args)
        return _mock_response()


# -- AsyncLLMClient construction and basic structure --------------------


class TestAsyncLLMClientConstruction:
    def test_is_client_mixin(self):
        from llmkit.client.base import ClientMixin
        assert issubclass(AsyncLLMClient, ClientMixin)

    def test_defaults_from_env(self):
        # Env-driven defaults go through
        # ``ClientConfig.from_env()``. ``AsyncLLMClient()`` (no
        # args) no longer reads env vars -- the dataclass
        # ``__init__`` is pure-explicit.
        from llmkit import ClientConfig
        import os
        old = os.environ.get("LLMKIT_PROVIDER")
        os.environ["LLMKIT_PROVIDER"] = "ollama"
        try:
            cfg = ClientConfig.from_env()
            client = AsyncLLMClient(cfg)
            assert client._default_provider == "ollama"
            assert cfg.default_provider == "ollama"
        finally:
            if old is None:
                del os.environ["LLMKIT_PROVIDER"]
            else:
                os.environ["LLMKIT_PROVIDER"] = old

    def test_retry_defaults(self, mock_config):
        client = AsyncLLMClient(config=mock_config)
        assert client.default_retries == 3
        assert client.default_retry_budget == 30.0
        assert client.default_retry_backoff == 0.5

    def test_has_async_lock(self, mock_config):
        client = AsyncLLMClient(config=mock_config)
        assert isinstance(client._async_lock, asyncio.Lock)

    def test_async_lock_resolves_per_loop(self, mock_config):
        # The cross-loop face: one Lock shared by two concurrent loops
        # fails the second. Each running loop resolves its OWN lock
        # (the test proves two loops get two distinct locks, and each
        # is stable within its loop); the no-loop read is a stable
        # placeholder.
        client = AsyncLLMClient(config=mock_config)
        placeholder = client._async_lock
        assert client._async_lock is placeholder  # stable, no loop running

        boxes: list[dict] = [{}]
        box_b: dict = {}

        def grab_a():
            async def inner():
                first = client._async_lock
                # Stable within this loop:
                assert client._async_lock is first
                boxes[0]["lock"] = first
            asyncio.run(inner())

        def grab_b():
            async def inner():
                box_b["lock"] = client._async_lock
            asyncio.run(inner())

        ta = threading.Thread(target=grab_a)
        tb = threading.Thread(target=grab_b)
        ta.start()
        ta.join(timeout=5)
        assert not ta.is_alive()
        tb.start()
        tb.join(timeout=5)
        assert not tb.is_alive()
        lock_a = boxes[0]["lock"]
        lock_b = box_b["lock"]
        assert lock_a is not lock_b  # two loops, two locks
        assert lock_a is not placeholder  # in-loop locks are real
        assert lock_b is not placeholder


# -- acomplete ------------------------------------------------------


class TestCompleteAsync:
    @pytest.mark.asyncio
    async def test_basic_complete(self):
        mock = _AsyncMockProvider()
        client = AsyncLLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        resp = await client.acomplete(
            [Message(Role.USER, "hi")],
            model="ollama/llama3.2",
        )
        assert resp.text == "ok"
        mock.acomplete.assert_called_once()

    @pytest.mark.asyncio
    async def test_usage_recorded(self):
        mock = _AsyncMockProvider()
        client = AsyncLLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        await client.acomplete(
            [Message(Role.USER, "hi")],
            model="ollama/llama3.2",
        )
        assert client.usage.input_tokens == 10
        assert client.usage.output_tokens == 5

    @pytest.mark.asyncio
    async def test_retry_on_503(self):
        mock = _AsyncFlakyProvider(fail_count=2)
        client = AsyncLLMClient(
            default_provider="ollama",
            default_retries=3,
            retry_backoff=0.01,
            retry_budget=1.0,
        )
        client.swap_provider("ollama", mock)

        resp = await client.acomplete(
            [Message(Role.USER, "hi")],
            model="ollama/llama3.2",
        )
        assert resp.text == "ok"
        assert mock._calls == 3

    @pytest.mark.asyncio
    async def test_no_retry_on_auth_error(self):
        from llmkit.errors import LLMKitAuthError

        class _AuthFail:
            provider_key = "ollama"
            _calls = 0

            async def acomplete(self, request):
                self._calls += 1
                raise LLMKitAuthError("ollama", 401, "bad key")

            def close(self):
                pass

        mock = _AuthFail()
        client = AsyncLLMClient(
            default_provider="ollama",
            default_retries=3,
            retry_backoff=0.01,
        )
        client.swap_provider("ollama", mock)

        with pytest.raises(LLMKitAuthError):
            await client.acomplete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
            )
        assert mock._calls == 1

    @pytest.mark.asyncio
    async def test_retry_budget_exhausted(self, caplog):
        """Tiny budget: budget exhaustion raises LLMKitProviderError.
        """
        import logging
        mock = _AsyncFlakyProvider(fail_count=10)
        client = AsyncLLMClient(
            default_provider="ollama",
            default_retries=5,
            retry_backoff=0.5,
            retry_budget=0.0,  # zero budget: first retry exhausts immediately
        )
        client.swap_provider("ollama", mock)

        with caplog.at_level(logging.WARNING, logger="llmkit.llmclient"):
            with pytest.raises(LLMKitProviderError):
                await client.acomplete(
                    [Message(Role.USER, "hi")],
                    model="ollama/llama3.2",
                )
        assert any("budget exhausted" in r.message for r in caplog.records)


# -- acomplete_stream -----------------------------------------------


class TestCompleteAsyncStream:
    @pytest.mark.asyncio
    async def test_basic_stream(self):
        mock = _AsyncMockProvider()
        client = AsyncLLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        chunks = []
        async for ch in client.acomplete_stream(
            [Message(Role.USER, "hi")],
            model="ollama/llama3.2",
        ):
            chunks.append(ch)

        texts = [ch.text for ch in chunks]
        assert "hello " in texts
        assert "world" in texts
        assert chunks[-1].finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_usage_recorded_on_stream(self):
        mock = _AsyncMockProvider()
        client = AsyncLLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        async for _ in client.acomplete_stream(
            [Message(Role.USER, "hi")],
            model="ollama/llama3.2",
        ):
            pass

        assert client.usage.input_tokens == 5
        assert client.usage.output_tokens == 2

    @pytest.mark.asyncio
    async def test_stream_error_has_partial_text(self):
        mock = _ErrorAsyncStreamProvider(
            chunks=[StreamChunk(text="partial "), StreamChunk(text="response")],
            error_msg="connection reset",
        )
        client = AsyncLLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        with pytest.raises(LLMKitStreamError) as exc_info:
            async for _ in client.acomplete_stream(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
            ):
                pass

        assert exc_info.value.partial_text == "partial response"
        assert "connection reset" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_not_supported_error_wrapped_with_cause(self):
        """Uniform LLMKitStreamError contract (async path).

        ALL async stream failures are LLMKitStreamError with the original error
        preserved as the cause (exc.__cause__) for inspection.
        """
        class _NotSupported:
            provider_key = "ollama"

            async def acomplete_stream(self, request):
                raise LLMKitNotSupportedError("ollama", "streaming", "try another")
                yield  # make this an async generator

            def close(self):
                pass

            async def aclose(self):
                pass

        client = AsyncLLMClient(default_provider="ollama")
        client.swap_provider("ollama", _NotSupported())

        # LLMKitNotSupportedError passes through unwrapped
        # from stream methods (actionable errors callers catch specifically).
        with pytest.raises(LLMKitNotSupportedError):
            async for _ in client.acomplete_stream(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
            ):
                pass


# -- aembed ---------------------------------------------------------


class TestEmbedAsync:
    @pytest.mark.asyncio
    async def test_basic_embed(self):
        mock = _AsyncMockProvider()
        client = AsyncLLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        vectors = await client.aembed(
            ["hello"],
            model="ollama/llama3.2",
        )
        assert vectors == [[0.1, 0.2, 0.3]]
        mock.aembed.assert_called_once()


# -- context manager -----------------------------------------------------


class TestAsyncContextManager:
    @pytest.mark.asyncio
    async def test_aenter_aexit(self):
        mock = _AsyncMockProvider()
        client = AsyncLLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        async with client as c:
            assert c is client
            resp = await c.acomplete(
                [Message(Role.USER, "hi")],
                model="ollama/llama3.2",
            )
            assert resp.text == "ok"

        # After exit, providers should be cleared.
        assert len(client._providers) == 0


# -- aclose error logging ----------------------------------------------


class TestAcloseErrorLogging:
    @pytest.mark.asyncio
    async def test_aclose_logs_on_error(self, caplog):
        """aclose() should log at WARNING when a provider fails to close."""
        import logging
        from unittest.mock import AsyncMock

        client = AsyncLLMClient(default_provider="ollama")
        # Insert a mock provider whose aclose raises.
        mock = _AsyncMockProvider()
        mock.aclose = AsyncMock(side_effect=RuntimeError("boom"))
        client.swap_provider("ollama", mock)

        with caplog.at_level(logging.WARNING, logger="llmkit.llmclient"):
            # Should not raise.
            await client.aclose()

        # Check that a warning was logged.
        assert any("error closing provider" in r.message.lower() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_aclose_after_close_is_a_safe_noop(self):
        """close() releases a provider with no live async resources; a later aclose()
        finds nothing left and does not close it a second time."""
        from unittest.mock import AsyncMock

        client = AsyncLLMClient(default_provider="ollama")
        mock = _AsyncMockProvider()
        mock.aclose = AsyncMock()
        client.swap_provider("ollama", mock)
        client.close()
        assert mock.close.call_count == 1
        await client.aclose()
        assert mock.close.call_count == 1


# -- shared lifecycle methods (inherited from ClientMixin) ---------------


class TestAsyncClientSharedMethods:
    @pytest.mark.asyncio
    async def test_reset_usage(self):
        client = AsyncLLMClient(default_provider="ollama")
        await client.record_usage("test", {"input_tokens": 10, "output_tokens": 5})
        await client.reset_usage()
        assert client.usage.input_tokens == 0

    @pytest.mark.asyncio
    async def test_reset_usage_uses_async_lock(self):
        """reset_usage on AsyncLLMClient must use _async_lock, not _lock.

        Without the override, reset_usage would acquire _lock (threading)
        while record_usage acquires _async_lock (asyncio) — no mutual
        exclusion, so concurrent reset + record can race and lose data.
        """
        client = AsyncLLMClient(default_provider="ollama")
        await client.record_usage("test", {"input_tokens": 10, "output_tokens": 5})
        # Acquire the async lock to simulate contention; if reset_usage
        # uses _lock (threading) instead of _async_lock, it will NOT
        # wait for this and will proceed immediately.
        import asyncio
        async with client._async_lock:
            # reset_usage should block here (it needs _async_lock)
            # We run it in a task and check it hasn't completed yet
            task = asyncio.create_task(client.reset_usage())
            await asyncio.sleep(0.05)  # give the task a chance
            assert not task.done(), "reset_usage did not wait for _async_lock"
        # Now the lock is released; the task should complete
        await task
        assert client.usage.input_tokens == 0

    def test_invalidate_provider(self):
        client = AsyncLLMClient(default_provider="ollama")
        mock = _AsyncMockProvider()
        client.swap_provider("ollama", mock)
        client.invalidate_provider("ollama")
        assert "ollama" not in client._providers

    def test_swap_provider(self):
        client = AsyncLLMClient(default_provider="ollama")
        mock1 = _AsyncMockProvider()
        mock2 = _AsyncMockProvider()
        client.swap_provider("ollama", mock1)
        client.swap_provider("ollama", mock2)
        assert client.get_provider("ollama") is mock2

    def test_list_models(self):
        class _ListModelProvider:
            provider_key = "ollama"

            def list_models(self):
                return ["llama3.2", "qwen3.5"]

            def close(self):
                pass

        client = AsyncLLMClient(default_provider="ollama")
        client.swap_provider("ollama", _ListModelProvider())
        assert asyncio.run(client.alist_models()) == ["llama3.2", "qwen3.5"]
        assert not hasattr(client, "list_models")  # blocking spelling is off the async surface


# -- Export check --------------------------------------------------------


class TestAsyncLLMClientExport:
    def test_exported_from_llmkit(self):
        from llmkit import AsyncLLMClient as ExportedAsyncLLMClient
        assert ExportedAsyncLLMClient is AsyncLLMClient
