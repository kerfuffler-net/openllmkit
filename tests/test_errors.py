"""Tests for the error hierarchy."""

from __future__ import annotations

from llmkit.errors import (
    LLMKitAuthError,
    LLMKitError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitQuotaError,
    LLMKitRateLimitError,
)


def test_provider_error_includes_context():
    e = LLMKitProviderError("ollama", 500, "boom")
    s = str(e)
    assert "ollama" in s
    assert "500" in s
    assert "boom" in s


def test_provider_error_omits_status_prefix_when_none():
    e = LLMKitProviderError("ollama", None, "transport error")
    s = str(e)
    # No stray '?' prefix; just the provider and message.
    assert s == "[ollama] transport error"


def test_auth_error_is_provider_error():
    e = LLMKitAuthError("anthropic", 401, "bad key")
    assert isinstance(e, LLMKitError)
    assert isinstance(e, LLMKitProviderError)
    assert e.status == 401


def test_rate_limit_error_is_provider_error():
    e = LLMKitRateLimitError("anthropic", 429, "slow down")
    assert isinstance(e, LLMKitProviderError)
    assert e.status == 429


def test_quota_error_is_provider_error():
    """LLMKitQuotaError is a LLMKitProviderError subclass for non-transient 429s."""
    e = LLMKitQuotaError("openai", 429, "insufficient_quota")
    assert isinstance(e, LLMKitError)
    assert isinstance(e, LLMKitProviderError)
    assert e.status == 429
    assert "openai" in str(e)
    assert "insufficient_quota" in str(e)


def test_quota_error_distinct_from_rate_limit():
    """LLMKitQuotaError and LLMKitRateLimitError are siblings, not parent/child."""
    q = LLMKitQuotaError("openai", 429, "out of tokens")
    r = LLMKitRateLimitError("openai", 429, "slow down")
    assert not isinstance(q, LLMKitRateLimitError)
    assert not isinstance(r, LLMKitQuotaError)


def test_not_supported_error_carries_hint():
    e = LLMKitNotSupportedError("anthropic", "embeddings", hint="use ollama/foo")
    assert e.provider == "anthropic"
    assert e.capability == "embeddings"
    s = str(e)
    assert "anthropic" in s
    assert "embeddings" in s
    assert "ollama/foo" in s


# -- base class billing detection (spec 090) -----------------

def _resp(content: bytes, status: int = 429):
    import httpx
    return httpx.Response(
        status_code=status,
        request=httpx.Request("POST", "http://x/"),
        content=content,
    )


def test_base_402_is_quota_error_unconditionally():
    """402 Payment Required -> LLMKitQuotaError for every provider, no body
    check (spec 090 step 1)."""
    from llmkit.providers.gemini import GeminiProvider

    p = GeminiProvider(api_key="test-key")
    err = p._http_error(_resp(b"", status=402))
    assert isinstance(err, LLMKitQuotaError)
    assert err.status == 402


def test_base_429_bare_words_are_rate_limit():
    """A 429 whose message contains the bare words "quota" or "credit" is
    LLMKitRateLimitError, not LLMKitQuotaError (fail-toward-retryable)."""
    from llmkit.providers.openai import OpenAIProvider

    p = OpenAIProvider(api_key="test-key")
    r = _resp(b'{"error": {"message": "quota exceeded, try again later"}}')
    assert isinstance(p._http_error(r), LLMKitRateLimitError)

    r2 = _resp(b'{"error": {"message": "your credit balance is being processed"}}')
    assert isinstance(p._http_error(r2), LLMKitRateLimitError)


def test_base_429_echoed_billing_in_body_is_rate_limit():
    """Raw-body scanning is banned: a 429 whose full body (request
    echo included) contains "billing" but whose error-message field is
    clean is a rate limit."""
    from llmkit.providers.openai import OpenAIProvider

    p = OpenAIProvider(api_key="test-key")
    body = b'{"request": {"prompt": "help me fix my billing issue"}, '            b'"error": {"message": "rate limited, retry after 30s"}}'
    assert isinstance(p._http_error(_resp(body)), LLMKitRateLimitError)


def test_error_code_and_message_extractor_shapes():
    """The base extractor returns (code, message) for the common body
    shapes and (None, message) otherwise -- extraction only, no
    classification. A structured code of 0 stays "0" (0 is a real
    value); missing or empty-string code falls back to type."""
    from llmkit.providers.openai import OpenAIProvider

    p = OpenAIProvider(api_key="test-key")

    # error object with code + message (OpenAI shape)
    code, msg = p._error_code_and_message(
        _resp(b'{"error": {"code": "insufficient_quota", "message": "out"}}')
    )
    assert code == "insufficient_quota"
    assert msg == "out"

    # code of 0: falsy in Python but a real structured code -- it must
    # not fall back to the type field (the or-short-circuit dropped it).
    code, msg = p._error_code_and_message(
        _resp(b'{"error": {"code": 0, "type": "api_error", "message": "bad"}}')
    )
    assert code == "0"
    assert msg == "bad"

    # empty-string code: no structure -- the type fallback fires (the
    # old or-face restored; only a real code face blocks the fallback).
    code, msg = p._error_code_and_message(
        _resp(b'{"error": {"code": "", "type": "api_error", "message": "empty"}}')
    )
    assert code == "api_error"
    assert msg == "empty"

    # error object with type (Anthropic shape; code falls back to type)
    code, msg = p._error_code_and_message(
        _resp(b'{"error": {"type": "billing_limit_error", "message": "no funds"}}')
    )
    assert code == "billing_limit_error"
    assert msg == "no funds"

    # error as bare string (Ollama shape)
    code, msg = p._error_code_and_message(_resp(b'{"error": "Insufficient credits"}'))
    assert code is None
    assert msg == "Insufficient credits"

    # top-level message field
    code, msg = p._error_code_and_message(_resp(b'{"message": "payment required"}'))
    assert code is None
    assert msg == "payment required"

    # unparseable body: no crash, status-line message
    code, msg = p._error_code_and_message(_resp(b"not json"))
    assert code is None
    assert msg == "HTTP 429"

    # non-dict JSON body: no crash
    code, msg = p._error_code_and_message(_resp(b'["billing"]'))
    assert code is None
    assert msg == "HTTP 429"
