"""Structural tripwires for the stream-template dedup.

The 12 provider streaming methods (6 HTTP providers x
sync/async) must route through the shared stream skeleton
(:mod:`llmkit.stream_template`), not regrow per-method wrapper
scaffolding (HTTP context handling, 4xx body reads, pump drives,
error mapping, truncated-chunk finallys). These pins are the
dedup's regression guard, mirroring the OpenAI dedup tripwires
for the preflight/final helpers.
"""

from __future__ import annotations

import dataclasses
import inspect

import pytest

from llmkit.providers.anthropic.provider import AnthropicProvider
from llmkit.providers.gemini import GeminiProvider
from llmkit.providers.ollama.provider import OllamaProvider
from llmkit.providers.openai.provider import OpenAIProvider
from llmkit.providers.openai_responses.provider import OpenAIResponsesProvider
from llmkit.providers.vllm.provider import VllmProvider

PROVIDERS = (
    (OpenAIProvider, "openai"),
    (AnthropicProvider, "anthropic"),
    (OllamaProvider, "ollama"),
    (GeminiProvider, "gemini"),
    (VllmProvider, "vllm"),
    (OpenAIResponsesProvider, "openai-responses"),
)

def _src(cls, method_name: str) -> str:
    return inspect.getsource(getattr(cls, method_name))


@pytest.mark.parametrize(("cls", "key"), PROVIDERS)
def test_sync_routes_through_template(cls, key):
    src = _src(cls, "complete_stream")
    assert "stream_template(" in src, (
        f"{key}.complete_stream no longer routes through the shared "
        f"stream template (the template-dedup regression)"
    )


@pytest.mark.parametrize(("cls", "key"), PROVIDERS)
def test_async_routes_through_template(cls, key):
    src = _src(cls, "acomplete_stream")
    assert "astream_template(" in src, (
        f"{key}.acomplete_stream no longer routes through the shared "
        f"stream template (the template-dedup regression)"
    )


def _strip_stream_hooks(src: str) -> str:
    """Remove every StreamHooks(...) construction (paren-balanced):
    the hook bodies are the provider-owned faces of stream opening --
    the template owns the HTTP context, the hooks open it."""
    out = []
    i = 0
    open_tag = "StreamHooks("
    while True:
        j = src.find(open_tag, i)
        if j < 0:
            out.append(src[i:])
            return "".join(out)
        out.append(src[i:j])
        depth = 0
        k = j + len(open_tag) - 1
        while k < len(src):
            ch = src[k]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    k += 1
                    break
            k += 1
        i = k


@pytest.mark.parametrize(("cls", "key"), PROVIDERS)
def test_no_regrown_http_context_scaffolding(cls, key):
    """A migrated method must not regrow the inline scaffolding the
    template owns: an HTTP ``with ... stream(`` context or a 4xx
    ``status_code >=`` branch in the method body is the drift the
    template dedup exists to kill. The provider-owned StreamHooks
    constructions are excluded first -- the hooks are the faces the
    template designates to open streams; any ``.stream(`` outside
    them is inline scaffolding."""
    for method_name in ("complete_stream", "acomplete_stream"):
        src = _strip_stream_hooks(_src(cls, method_name))
        assert "status_code >= 400" not in src, (
            f"{key}.{method_name} inlines a 4xx branch -- the template "
            f"owns status handling (the template-dedup regression)"
        )
        assert ".stream(" not in src, (
            f"{key}.{method_name} opens an HTTP context inline -- the "
            f"template owns it (the template-dedup regression)"
        )


def test_gemini_per_except_pump_closes_gone():
    """Gemini must not close its pump generator in every except
    arm; the template's finally owns the close."""
    src = inspect.getsource(GeminiProvider.complete_stream)
    assert "sse_gen.close()" not in src, (
        "Gemini still closes its pump per-except-arm; "
        "the template's finally owns the close"
    )


def test_template_owns_preflight_for_all():
    """Parity: the template enforces the method-named empty
    guard + full validate_messages for every provider's streaming
    pair -- the streaming validation gap stays closed
    mechanically, not per-provider."""
    from llmkit import stream_template

    src = inspect.getsource(stream_template)
    assert "requires at least one message" in src
    assert "validate_messages(" in src


def test_stream_hooks_carry_every_template_required_field():
    """The signature half of the routing law: every HTTP provider's
    stream pair builds StreamHooks naming every template-required hook
    -- a silently dropped hook strands the template's behavior."""
    from llmkit.stream_template import StreamHooks

    required = [f.name for f in dataclasses.fields(StreamHooks)]
    for cls, key in PROVIDERS:
        src = inspect.getsource(cls)
        for cls, key in PROVIDERS:
            src = inspect.getsource(cls)
            if "StreamHooks(" in src:
                for hook in required:
                    assert hook in src, (
                        f"{key} no longer names StreamHooks.{hook} -- the "
                        f"template-required signature regressed"
                    )
                assert src.count("StreamHooks(") >= 2, (
                    f"{key} builds hooks fewer than twice (its sync/async "
                    f"stream pair no longer rides the template)"
                )
            else:
                # The inherited-hooks face: the pair is the base's,
                # hook-complete by construction. An override that
                # drops the construction strands the template, so
                # the override itself is the regression.
                assert "complete_stream" not in src, (
                    f"{key} overrides complete_stream without building "
                    f"StreamHooks -- the template-required signature "
                    f"regressed"
                )
                assert "acomplete_stream" not in src, (
                    f"{key} overrides acomplete_stream without building "
                    f"StreamHooks -- the template-required signature "
                    f"regressed"
                )
                base = cls.__mro__[1]
                base_src = inspect.getsource(base)
                for hook in required:
                    assert hook in base_src, (
                        f"{key} inherits {base.__name__} whose hooks no "
                        f"longer name StreamHooks.{hook}"
                    )
                assert base_src.count("StreamHooks(") >= 2, (
                    f"{key} inherits {base.__name__} which no longer "
                    f"builds both hooks faces"
                )

def test_read_body_guard_lives_in_template():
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
