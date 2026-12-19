"""Mirrors for the boundary-validation and bounded-error-body cures:
the non-streaming complete paths validate messages before resolving a
provider, and the stream templates read 4xx bodies under the same byte
bound the non-streaming parse enforces."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager

import httpx
import pytest

from llmkit.client import AsyncLLMClient, LLMClient
from llmkit.client_config import ClientConfig
from llmkit.errors import LLMKitProviderError, LLMKitRequestError
from llmkit.messages import Message, Role
from llmkit.provider import _RESPONSE_BODY_MAX_BYTES
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.stream_template import (
    _LIMITED_ERROR_BODY_BYTES,
    StreamHooks,
    astream_template,
    stream_template,
)

pytestmark = pytest.mark.usefixtures("_mock_env")


def _resolve_boom(*args, **kwargs):
    raise AssertionError("resolve ran before boundary validation")


def _hooks_4xx(status: int, body: bytes, is_async: bool = False):
    """Hooks whose stream answers with one HTTP error response of
    ``body``; ``holder`` records the response the mapper receives."""
    lifecycle = StreamLifecycle("testprovider")
    holder: dict[str, httpx.Response] = {}

    if is_async:
        @asynccontextmanager
        async def _cm():
            yield httpx.Response(status_code=status, content=body, request=None)
    else:
        @contextmanager
        def _cm():
            yield httpx.Response(status_code=status, content=body, request=None)

    def open_stream():
        return _cm()

    def http_error(resp: httpx.Response) -> LLMKitProviderError:
        holder["resp"] = resp
        message = resp.text or f"HTTP {status}"
        return LLMKitProviderError("testprovider", status, message)

    def events(resp):  # unreachable on the 4xx path
        return iter(())

    def step_fn(_ev):  # unreachable on the 4xx path
        raise AssertionError("step_fn must not run on a 4xx response")

    def stop_after():
        return False

    hooks = StreamHooks(
        open_stream=open_stream,
        http_error=http_error,
        events=events,
        step_fn=step_fn,
        stop_after=stop_after,
        lifecycle=lifecycle,
        final_chunk_fn=lifecycle.truncated_final_chunk,
    )
    return hooks, holder


class TestCompleteValidatesBoundary:
    def test_sync_complete_rejects_none_messages(self):
        client = LLMClient()
        with pytest.raises(LLMKitRequestError, match="got None"):
            client.complete(None, model="mock/helmsman")

    def test_sync_complete_rejects_non_message_entry(self):
        client = LLMClient()
        with pytest.raises(LLMKitRequestError, match="expected Message"):
            client.complete([42], model="mock/helmsman")

    @pytest.mark.asyncio
    async def test_async_complete_rejects_none_messages(self):
        client = AsyncLLMClient(config=ClientConfig())
        with pytest.raises(LLMKitRequestError, match="got None"):
            await client.acomplete(None, model="mock/helmsman")

    def test_complete_validates_before_resolve(self):
        # Booby-trap: a poisoned _resolve proves this executor door
        # rejects unvalidated messages before any resolution work.
        client = LLMClient()
        monkeypatch = pytest.MonkeyPatch()
        try:
            monkeypatch.setattr(client, "_resolve", _resolve_boom)
            with pytest.raises(LLMKitRequestError, match="got None"):
                client.complete(None, model="mock/helmsman")
        finally:
            monkeypatch.undo()

    @pytest.mark.asyncio
    async def test_acomplete_validates_before_resolve(self):
        client = AsyncLLMClient(config=ClientConfig())
        monkeypatch = pytest.MonkeyPatch()
        try:
            monkeypatch.setattr(client, "_resolve", _resolve_boom)
            with pytest.raises(LLMKitRequestError, match="got None"):
                await client.acomplete(None, model="mock/helmsman")
        finally:
            monkeypatch.undo()


class TestBounded4xxErrorBody:
    def test_sync_small_body_message_preserved(self):
        body = b'{"error":{"message":"quota blown"}}'
        hooks, holder = _hooks_4xx(503, body)
        msgs = [Message(role=Role.USER, content="hi")]
        with pytest.raises(LLMKitProviderError, match="quota blown"):
            list(stream_template(
                provider_key="testprovider", method="complete_stream",
                messages=msgs, hooks=hooks,
            ))
        assert holder["resp"].text == '{"error":{"message":"quota blown"}}'

    def test_sync_large_body_read_is_bounded(self):
        body = b'{"error":{"message":"' + b"x" * 600_000 + b'"}}'
        hooks, holder = _hooks_4xx(503, body)
        msgs = [Message(role=Role.USER, content="hi")]
        with pytest.raises(LLMKitProviderError):
            list(stream_template(
                provider_key="testprovider", method="complete_stream",
                messages=msgs, hooks=hooks,
            ))
        assert len(holder["resp"].content) == _LIMITED_ERROR_BODY_BYTES

    @pytest.mark.asyncio
    async def test_async_large_body_read_is_bounded(self):
        body = b'{"error":{"message":"' + b"x" * 600_000 + b'"}}'
        hooks, holder = _hooks_4xx(503, body, is_async=True)
        msgs = [Message(role=Role.USER, content="hi")]
        with pytest.raises(LLMKitProviderError):
            async for _chunk in astream_template(
                provider_key="testprovider", method="complete_stream",
                messages=msgs, hooks=hooks,
            ):
                pass
        assert len(holder["resp"].content) == _LIMITED_ERROR_BODY_BYTES

    def test_error_bound_matches_parse_bound(self):
        assert _LIMITED_ERROR_BODY_BYTES == _RESPONSE_BODY_MAX_BYTES

    def test_single_oversized_chunk_never_buffers_whole(self):
        """A hostile single chunk larger than the bound must not live
        fully in memory: the collar slices as it arrives, keeping the
        peak near the bound instead of the chunk size.
        The peak stays near the bound even against a multi-megabyte chunk."""
        import tracemalloc

        big = b"y" * 8_388_608
        hooks, holder = _hooks_4xx(503, big)
        msgs = [Message(role=Role.USER, content="hi")]
        tracemalloc.start()
        try:
            with pytest.raises(LLMKitProviderError):
                list(stream_template(
                    provider_key="testprovider", method="complete_stream",
                    messages=msgs, hooks=hooks,
                ))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(holder["resp"].content) == _LIMITED_ERROR_BODY_BYTES
        # the collar keeps the peak near the bound, never near the chunk size
        # the collar's law: stacked bound-sized faces stay far under one
        # buffered chunk -- 6x the bound admits the real face stack and can
        # never admit the 8MiB chunk itself
        assert peak < _LIMITED_ERROR_BODY_BYTES * 6


class TestM44FailureArmKeepsStatus:
    """Behavioral mirror of the M44 arm: an error-body read that dies
    mid-stream leaves the ORIGINAL response (status intact) with the
    mapper instead of discarding it."""

    @pytest.mark.parametrize("is_async", [False, True])
    def test_read_failure_keeps_status(self, is_async):
        class _DyingResp:
            status_code = 503
            content = b""

            @property
            def request(self):
                raise AttributeError("no request face")

            def iter_bytes(self):
                yield b'{"err'
                raise httpx.ReadError("mid-read death")

            async def aiter_bytes(self):
                yield b'{"err'
                raise httpx.ReadError("mid-read death")

        holder: dict[str, httpx.Response] = {}
        lifecycle = StreamLifecycle("testprovider")
        dying = _DyingResp()

        def http_error(resp):
            holder["resp"] = resp
            return LLMKitProviderError("testprovider", resp.status_code, "boom")

        if is_async:
            @asynccontextmanager
            async def _cm():
                yield dying
        else:
            @contextmanager
            def _cm():
                yield dying

        hooks = StreamHooks(
            open_stream=lambda: _cm(),
            http_error=http_error,
            events=lambda r: iter(()),
            step_fn=lambda ev: [],
            stop_after=lambda: False,
            lifecycle=lifecycle,
            final_chunk_fn=lifecycle.truncated_final_chunk,
        )
        msgs = [Message(role=Role.USER, content="hi")]
        with pytest.raises(LLMKitProviderError):
            if is_async:
                async def _run():
                    async for _chunk in astream_template(
                        provider_key="testprovider",
                        method="complete_stream",
                        messages=msgs, hooks=hooks,
                    ):
                        pass

                asyncio.run(_run())
            else:
                list(stream_template(
                    provider_key="testprovider",
                    method="complete_stream",
                    messages=msgs, hooks=hooks,
                ))
        assert holder["resp"].status_code == 503
        # On a mid-read failure the mapper receives a bodyless
        # placeholder, never the original streamed response: the
        # status code survives, and the unreadable body cannot flow
        # the stream's remainder into _response_body's read. (The
        # request face rides unset -- httpx raises RuntimeError on
        # reading .request when it was never set.)
        assert holder["resp"] is not dying
        assert holder["resp"].content == b""
