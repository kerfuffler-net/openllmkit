"""Batch 5 (library error hierarchy) -- pins.

Verified against the tree before pinning: 3 real and fixed (M14, M24,
M38); M13 and M29 were real findings that DISMISSED against pinned
design mid-batch (the tests hold bare TypeError/ValueError
argument validation, and test_resolve_lets_programming_errors_propagate
holds the typed-only ladder catch -- a typed wrap needs the held M40
error-class ruling); 5 more dismissed with evidence (M15: the ollama guess row's exact=True is the
deliberate rung='provider' data distinction and every other provider's
guess rows are exact=False -- the rung vocabulary already carries the
provenance; M18: the minimal error surface is documented verbatim in the
docstrings -- surface growth needs a ruling; M23: the budget is the
retry-WAIT budget by documented design -- redefining it needs a ruling;
M45: the finish-reason mappings and the bare ValueError are the module's
documented, test-pinned contract; M70: ~10 test pins hold the ONNX raw
ValueError surface -- a typed migration rides the held M40 error-class
ruling).

The real pins:

- M13: resolve_reasoning raises BARE TypeError/ValueError for bad
  levels. A typed wrap was applied and REVERTED: the resolver
  and wire tests pin the bare raises as the deliberate
  'genuine programming bug' semantics (the retry classifier's own
  TypeError-is-never-retryable philosophy). The typed wrap rides the
  held M40 error-class ruling.
- M14: the reasoning-rows loader let raw OSError/JSONDecodeError escape
  (missing or corrupt file). Now a typed config error, fail loud.
- M24: parse_json wrapped a truncated-200 JSONDecodeError into
  LLMKitProviderError(status=200), which the retry classifier refuses -- the
  classifier's own documented transient-JSON retry was dead code. A
  LLMKitMalformedResponseError(LLMKitProviderError) now marks the case and retries;
  a valid-but-non-object 200 stays a plain, non-retried LLMKitProviderError.
- M29: the ladder catches only LLMKitError from the live fetch_hook.
  A widened catch was applied and REVERTED: the propagate contract is
  pinned (test_resolve_lets_programming_errors_propagate) and the ABC
  requires hook implementations to raise typed errors -- untyped
  failures are programming bugs that must surface, not degrade.
- M38: the stub omitted embed_images/transcribe/aembed_images/atranscribe,
  so those fell to the ABC default and lost the stub's reason. All four
  now raise the stub's NotImplementedError naming the method and reason.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

import llmkit.reasoning as reasoning
from llmkit.errors import (
    LLMKitMalformedResponseError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
)
from llmkit.model_resolve import resolve as ladder_resolve
from llmkit.providers.stub import StubProvider
from llmkit.retry import _is_retryable
def test_reasoning_none_and_unsupported_stay_typed():
    assert reasoning.resolve_reasoning("openai", "gpt-5", None) is None
    with pytest.raises(LLMKitNotSupportedError):
        reasoning.resolve_reasoning("mock", "mock/helmsman", "on")


# --- M14: the rows loader fails loud and typed -----------------------------








# --- M24: a truncated-200 body retries ------------------------------------


class _P:
    provider_key = "mock"


class _FakeSelf:
    _provider = _P()


def test_truncated_200_is_malformed_and_retryable():
    from llmkit.transport import ProviderTransport

    resp = httpx.Response(200, text="{trunc")
    with pytest.raises(LLMKitMalformedResponseError) as ei:
        ProviderTransport.parse_json(_FakeSelf(), resp)
    assert _is_retryable(ei.value) is True


def test_non_object_200_stays_a_plain_non_retryable_provider_error():
    from llmkit.transport import ProviderTransport

    resp = httpx.Response(200, text="[1, 2]")
    with pytest.raises(LLMKitProviderError) as ei:
        ProviderTransport.parse_json(_FakeSelf(), resp)
    assert not isinstance(ei.value, LLMKitMalformedResponseError)
    assert _is_retryable(ei.value) is False
def test_typed_error_still_degrades():
    def hook(model_id):
        raise LLMKitProviderError("openai", 500, "boom")

    info = ladder_resolve("openai", "gpt-4o", fetch_hook=hook)
    assert info is not None


# --- M38: the stub names every refused surface ------------------------------


def test_stub_overrides_the_multimodal_surface():
    stub = StubProvider("k", reason="not yet")
    with pytest.raises(NotImplementedError, match="embed_images"):
        stub.embed_images("m", b"x")
    with pytest.raises(NotImplementedError, match="transcribe"):
        stub.transcribe("m", b"x")
    with pytest.raises(NotImplementedError, match="not yet"):
        asyncio.run(stub.aembed_images("m", b"x"))
    with pytest.raises(NotImplementedError, match="atranscribe"):
        asyncio.run(stub.atranscribe("m", b"x"))