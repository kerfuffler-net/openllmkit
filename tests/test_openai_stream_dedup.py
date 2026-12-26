"""Regression pins for the OpenAI sync/async streaming dedup.

``complete_stream`` and
``acomplete_stream`` in ``llmkit.providers.openai.provider`` were ~95%
duplicated (~190 lines each) -- the same preflight block (message
validation, deferred ``partialjson`` import, payload build, URL, stream
state) and the same truncated-chunk finally contract, differing only in
the httpx transport primitives. Spec 102 keeps the sync/async split
per-transport (a sync generator cannot consume ``aiter_lines()``), but
the transport-agnostic regions now live once in ``sse.py``:

- ``_openai_stream_prepare`` -- the shared preflight.
- ``_openai_stream_final`` -- the shared truncated-chunk contract
  (early-close guard + in-flight flush + final chunk builder).

These tests pin the dedup: the structural tripwires fail if either
method grows its own copy of the preflight or finally block back, and
the behavioral tests pin the error contracts the shared preflight
provides (empty-message validation names the calling method; a tools
stream without the optional ``partialjson`` install raises
LLMKitNotSupportedError on both transports).
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import asyncio
import sys
from pathlib import Path

import pytest

from llmkit.errors import LLMKitRequestError, LLMKitNotSupportedError
from llmkit.messages import Message, Role

_PROVIDER_SRC = (
    Path(__file__).resolve().parent.parent
    / "src" / "llmkit" / "providers" / "openai" / "provider.py"
)


def _read_provider_src() -> str:
    return _PROVIDER_SRC.read_text(encoding="utf-8")


def _bare_openai_provider():
    """A minimally-constructed OpenAIProvider for preflight tests.

    ``__new__`` skips ``__init__`` (which would require a real API key),
    so the attributes the shared preflight reads at its call site are set
    by hand. ``base_url`` is read by the provider's call site to pass into
    ``_openai_stream_prepare``; ``provider_key`` is already a ClassVar.
    """
    from llmkit.providers.openai.provider import OpenAIProvider

    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider.base_url = "https://api.openai.com"
    return provider


# --- structural tripwires ------------------------------------------------


def test_both_streams_call_shared_preflight():
    """Both transports' methods must call the shared preflight; a method
    that regrows its own inline block is the drift the dedup exists to kill."""
    import inspect

    from llmkit.providers.openai.provider import OpenAIProvider

    for method_name in ("complete_stream", "acomplete_stream"):
        source = inspect.getsource(getattr(OpenAIProvider, method_name))
        assert "_openai_stream_prepare(" in source, (
            f"{method_name} no longer calls _openai_stream_prepare -- "
            f"the dedup regressed"
        )


def test_both_streams_call_shared_final_contract():
    """Both transports' finally blocks must delegate to the shared
    truncated-chunk contract helper."""
    import inspect

    from llmkit.providers.openai.provider import OpenAIProvider

    for method_name in ("complete_stream", "acomplete_stream"):
        source = inspect.getsource(getattr(OpenAIProvider, method_name))
        assert "_openai_stream_final(" in source, (
            f"{method_name} no longer calls _openai_stream_final -- "
            f"the truncated-chunk contract duplicated again"
        )


def test_no_inline_partialjson_block_in_provider():
    """The deferred partialjson import block (and its LLMKitNotSupportedError
    hint) lives once, in sse.py's shared preflight. The provider module
    must not carry a copy -- the string below appears exactly zero times
    in provider.py after the dedup."""
    src = _read_provider_src()
    assert 'import partialjson' not in src, (
        "provider.py regrew an inline 'import partialjson' block; the "
        "deferred import belongs in _openai_stream_prepare only"
    )


def test_partialjson_import_lives_once_in_sse():
    """The deferred import has exactly one home: sse.py."""
    sse_src = (
        _PROVIDER_SRC.parent / "sse.py"
    ).read_text(encoding="utf-8")
    assert "import partialjson" in sse_src


# --- behavioral pins ------------------------------------------------------


def test_sync_empty_messages_error_names_method():
    """The shared preflight validates the message list and names the
    calling method in the error (the old sync body said
    'complete_stream() requires at least one message')."""
    provider = _bare_openai_provider()
    with pytest.raises(LLMKitRequestError) as excinfo:
        gen = provider.complete_stream(CompletionRequest("gpt-4o", []))
        next(gen)
    assert "complete_stream() requires at least one message" in str(excinfo.value)


def test_async_empty_messages_error_names_method():
    """Same contract on the async transport."""
    provider = _bare_openai_provider()

    async def run() -> None:
        gen = provider.acomplete_stream(CompletionRequest("gpt-4o", []))
        await gen.__anext__()

    with pytest.raises(LLMKitRequestError) as excinfo:
        asyncio.run(run())
    assert "acomplete_stream() requires at least one message" in str(excinfo.value)


def test_sync_tools_stream_without_partialjson_raises_not_supported(monkeypatch):
    """tools= with the optional partialjson install absent raises
    LLMKitNotSupportedError (both transports, via the shared preflight).
    Setting sys.modules['partialjson'] = None makes the deferred import
    raise ImportError deterministically, regardless of install state."""

    monkeypatch.setitem(sys.modules, "partialjson", None)
    provider = _bare_openai_provider()

    # The preflight now runs full validate_messages, so the
    # messages must be real Message objects to reach the deferred-import
    # contract this test is actually exercising.
    with pytest.raises(LLMKitNotSupportedError) as excinfo:
        gen = provider.complete_stream(
            CompletionRequest("gpt-4o", [Message(Role.USER, "hi")], tools=[{"name": "t"}])
        )
        next(gen)
    assert "partialjson" in str(excinfo.value)


def test_async_tools_stream_without_partialjson_raises_not_supported(monkeypatch):
    """Async transport: the same deferred-import contract."""

    monkeypatch.setitem(sys.modules, "partialjson", None)
    provider = _bare_openai_provider()

    async def run() -> None:
        # Real Message objects so the preflight's
        # validate_messages passes and the deferred-import contract is
        # reached.
        gen = provider.acomplete_stream(
            CompletionRequest("gpt-4o", [Message(Role.USER, "hi")], tools=[{"name": "t"}])
        )
        await gen.__anext__()

    with pytest.raises(LLMKitNotSupportedError) as excinfo:
        asyncio.run(run())
    assert "partialjson" in str(excinfo.value)
