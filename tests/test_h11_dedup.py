"""Structural tripwires for the stream-template dedup (H11).

The 8 provider streaming methods (4 providers x
sync/async) must route through the shared stream skeleton
(:mod:`llmkit.stream_template`), not regrow per-method wrapper
scaffolding (HTTP context handling, 4xx body reads, pump drives,
error mapping, truncated-chunk finallys). These pins are the
dedup's regression guard, mirroring the H5 tripwires for the
OpenAI preflight/final helpers.
"""

from __future__ import annotations

import inspect

import pytest

from llmkit.providers.anthropic.provider import AnthropicProvider
from llmkit.providers.gemini import GeminiProvider
from llmkit.providers.ollama.provider import OllamaProvider
from llmkit.providers.openai.provider import OpenAIProvider

PROVIDERS = (
    (OpenAIProvider, "openai"),
    (AnthropicProvider, "anthropic"),
    (OllamaProvider, "ollama"),
    (GeminiProvider, "gemini"),
)


def _src(cls, method_name: str) -> str:
    return inspect.getsource(getattr(cls, method_name))


@pytest.mark.parametrize(("cls", "key"), PROVIDERS)
def test_sync_routes_through_template(cls, key):
    src = _src(cls, "complete_stream")
    assert "stream_template(" in src, (
        f"{key}.complete_stream no longer routes through the shared "
        f"stream template (Batch 7 H11 regression)"
    )


@pytest.mark.parametrize(("cls", "key"), PROVIDERS)
def test_async_routes_through_template(cls, key):
    src = _src(cls, "acomplete_stream")
    assert "astream_template(" in src, (
        f"{key}.acomplete_stream no longer routes through the shared "
        f"stream template (Batch 7 H11 regression)"
    )


@pytest.mark.parametrize(("cls", "key"), PROVIDERS)
def test_no_regrown_http_context_scaffolding(cls, key):
    """A migrated method must not regrow the inline scaffolding the
    template owns: an HTTP ``with ... stream(`` context or a 4xx
    ``status_code >=`` branch in the method body is the drift H11
    exists to kill."""
    for method_name in ("complete_stream", "acomplete_stream"):
        src = _src(cls, method_name)
        assert "status_code >= 400" not in src, (
            f"{key}.{method_name} inlines a 4xx branch -- the template "
            f"owns status handling (Batch 7 H11 regression)"
        )
        assert ".stream(\n" not in src and ".stream(" not in src.replace(
            "client().stream(", "") or "client().stream(" in src, (
            f"{key}.{method_name} opens an HTTP context inline -- the "
            f"template owns it (Batch 7 H11 regression)"
        )


def test_gemini_per_except_pump_closes_gone():
    """H3: Gemini must not close its pump generator in every except
    arm; the template's finally owns the close."""
    src = inspect.getsource(GeminiProvider.complete_stream)
    assert "sse_gen.close()" not in src, (
        "Gemini still closes its pump per-except-arm (H3 regression); "
        "the template's finally owns the close"
    )


def test_template_owns_preflight_for_all():
    """M21 parity: the template enforces the method-named empty
    guard + full validate_messages for every provider's streaming
    pair -- the streaming validation gap stays closed
    mechanically, not per-provider."""
    from llmkit import stream_template

    src = inspect.getsource(stream_template)
    assert "requires at least one message" in src
    assert "validate_messages(" in src


def test_m44_guard_lives_in_template():
    """The read-body guard (a failed 4xx body read must not discard
    the known status code) is uniform -- in the template, not
    per-provider -- and the read is bounded."""
    from llmkit import stream_template

    src = inspect.getsource(stream_template)
    assert "_bounded_error_read(resp)" in src
    assert "_bounded_error_aread(resp)" in src
    assert "except httpx.HTTPError:" in src
    bound = inspect.getsource(stream_template._bounded_error_read)
    assert "iter_bytes()" in bound and "_LIMITED_ERROR_BODY_BYTES" in bound
