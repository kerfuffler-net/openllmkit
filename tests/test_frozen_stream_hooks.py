"""The stream template takes one frozen StreamHooks value."""
import asyncio
import dataclasses
import inspect

import pytest

from llmkit.errors import LLMKitProviderError
from llmkit.messages import Message, Role
from llmkit.stream_lifecycle import StreamLifecycle
from llmkit.stream_template import StreamHooks, astream_template, stream_template
from llmkit.types import StreamChunk

M = [Message(Role.USER, "hi")]
FIELDS = ["open_stream", "http_error", "events", "step_fn", "stop_after", "lifecycle", "final_chunk_fn"]


class _Resp:
    status_code = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class _ErrResp(_Resp):
    status_code = 500

    def read(self):
        return b""

    async def aread(self):
        return b""

    def iter_bytes(self):
        return iter(())

    async def aiter_bytes(self):
        for chunk in ():
            yield chunk


async def _aiter(items):
    for i in items:
        yield i


def _hooks(resp=_Resp, final=None, is_async=False):
    return StreamHooks(
        open_stream=lambda: resp(),
        http_error=lambda r: LLMKitProviderError("mock", 500, "boom"),
        events=(lambda r: _aiter(["a", "b"])) if is_async else (lambda r: iter(["a", "b"])),
        step_fn=lambda e: [StreamChunk(text=e)],
        stop_after=lambda: False,
        lifecycle=StreamLifecycle("mock"),
        final_chunk_fn=lambda: final,
    )


def test_hooks_is_frozen_with_the_seven_fields():
    assert [f.name for f in dataclasses.fields(StreamHooks)] == FIELDS
    h = _hooks()
    with pytest.raises(dataclasses.FrozenInstanceError):
        h.step_fn = None  # type: ignore[misc]


def test_templates_take_hooks_not_loose_closures():
    for fn in (stream_template, astream_template):
        params = list(inspect.signature(fn).parameters)
        assert params == ["provider_key", "method", "messages", "hooks"]


def test_sync_template_streams_and_yields_final_chunk():
    fin = StreamChunk(text="", final=True)
    out = list(stream_template(provider_key="mock", method="complete_stream",
                               messages=M, hooks=_hooks(final=fin)))
    assert [c.text for c in out] == ["a", "b", ""] and out[-1].final


def test_async_template_streams_and_yields_final_chunk():
    fin = StreamChunk(text="", final=True)

    async def go():
        return [c async for c in astream_template(
            provider_key="mock", method="acomplete_stream", messages=M,
            hooks=_hooks(final=fin, is_async=True))]

    out = asyncio.run(go())
    assert [c.text for c in out] == ["a", "b", ""]


def test_http_error_hook_raises_typed_error_sync_and_async():
    with pytest.raises(LLMKitProviderError, match="boom"):
        list(stream_template(provider_key="mock", method="complete_stream",
                             messages=M, hooks=_hooks(resp=_ErrResp)))

    async def go():
        async for _ in astream_template(provider_key="mock", method="acomplete_stream",
                                        messages=M, hooks=_hooks(resp=_ErrResp, is_async=True)):
            pass

    with pytest.raises(LLMKitProviderError, match="boom"):
        asyncio.run(go())


def test_empty_messages_refused_naming_the_method():
    from llmkit.errors import LLMKitRequestError

    with pytest.raises(LLMKitRequestError, match="complete_stream"):
        list(stream_template(provider_key="mock", method="complete_stream",
                             messages=[], hooks=_hooks()))
