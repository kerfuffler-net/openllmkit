"""Library error-hierarchy pins.

Verified against the tree before pinning: three real and fixed; two
dismissed mid-pass against pinned
design (the tests hold bare TypeError/ValueError
argument validation, and test_resolve_lets_programming_errors_propagate
holds the typed-only ladder catch -- a typed wrap needs the held
error-class ruling); four more stand dismissed with evidence (the ollama guess row's exact=True is the
deliberate rung='provider' data distinction and every other provider's
guess rows are exact=False -- the rung vocabulary already carries the
provenance; the minimal error surface is documented verbatim in the
docstrings -- surface growth needs a ruling; the budget is the
retry-WAIT budget by documented design -- redefining it needs a ruling;
one verdict stands: the finish-reason mappings and the bare ValueError are the module's
documented, test-pinned contract; the ~10 test pins hold the ONNX raw
ValueError surface -- a typed migration rides the held error-class
ruling).

The real pins:

- resolve_reasoning raises BARE TypeError/ValueError for bad
  levels. The bare raises are the deliberate 'genuine programming
  bug' semantics (the retry classifier's own
  TypeError-is-never-retryable philosophy): resolve_reasoning must
  not wrap them, and the resolver and wire tests pin the choice.
- the reasoning-rows loader let raw OSError/JSONDecodeError escape
  (missing or corrupt file). Now a typed config error, fail loud.
- parse_json wrapped a truncated-200 JSONDecodeError into
  LLMKitProviderError(status=200), which the retry classifier refuses -- the
  classifier's own documented transient-JSON retry was dead code. A
  LLMKitMalformedResponseError(LLMKitProviderError) now marks the case and retries;
  a valid-but-non-object 200 stays a plain, non-retried LLMKitProviderError.
- the ladder's degrade net is the typed transport/decode family: the
  provider/transport error family plus the wire faces (httpx
  transport, JSON decode, OS transport). Every other face propagates
  (config, request, lifecycle, json, not-supported); programming-shaped
  hook failures propagate bare (test_resolve_lets_programming_errors_propagate);
  the ABC
  requires hook implementations to raise typed errors for transport --
  untyped failures are programming bugs that must surface, not degrade.
- the stub omitted embed_images/transcribe/aembed_images/atranscribe,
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


# --- a truncated-200 body retries ------------------------------------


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


def test_bare_programming_errors_are_never_retryable():
    # The classifier's deny default, pinned: the stream template's
    # bare arm (TypeError, AttributeError, KeyError, ValueError)
    # rides it. RuntimeError is the classifier's face only -- the
    # template's catch-all wraps it to the declared non-retryable
    # face. A future edit that makes any of these retryable
    # re-arms the retry-budget burn the arm exists to kill.
    for exc in (TypeError("x"), AttributeError("x"), KeyError("x"),
                ValueError("x"), RuntimeError("x")):
        assert _is_retryable(exc) is False


def test_decode_face_is_the_retryable_value_error():
    # The one ValueError that retries: a truncated 200 body is a
    # transient wire condition. The template's decode arm wraps it
    # to the status-None face for exactly this reason.
    from json import JSONDecodeError
    assert _is_retryable(JSONDecodeError("bad", "x", 0)) is True


def test_status_none_provider_error_reads_retryable():
    # The wrapped face the template produces for transport/decode:
    # status None is the transient read. The decode arm's wrap
    # cannot silently become non-retryable.
    assert _is_retryable(LLMKitProviderError("p", None, "x")) is True


def test_typed_error_still_degrades():
    def hook(model_id):
        raise LLMKitProviderError("openai", 500, "boom")

    info = ladder_resolve("openai", "gpt-4o", fetch_hook=hook)
    assert info is not None


def test_config_error_from_the_hook_propagates():
    """The narrowed net (provider/transport family plus the wire
    faces): a misconfigured hook is deterministic -- it propagates
    for the caching caller's ERROR face instead of degrading as a
    stale-metadata outage."""
    from llmkit.errors import LLMKitConfigurationError

    def hook(model_id):
        raise LLMKitConfigurationError("misconfigured hook")

    with pytest.raises(LLMKitConfigurationError):
        ladder_resolve("openai", "gpt-4o", fetch_hook=hook)


# --- the stub names every refused surface ------------------------------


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