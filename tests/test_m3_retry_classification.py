"""Regression pins for M3: type/status-based retry
classification.

The finding: ``_is_retryable`` re-attempted a ``ValueError`` when its
*message* contained one of seven phrases ("overloaded", "capacity",
"rate limit", ...). llmkit already classifies every HTTP failure into a
typed error at the boundary (spec 090/091), so the phrase matcher was a
second, redundant classifier that in practice never fired — the only
``ValueError`` that actually reaches it is ``JSONDecodeError`` (a 200
body truncated mid-JSON), whose message matches none of the phrases.

Fix (M3, per a web research pass of the OpenAI/Anthropic SDKs and LiteLLM —
none of which parse error text to decide retries):

- Delete the phrase matcher. Retry decisions are type/status-based only.
- ``JSONDecodeError`` (a malformed/truncated 200 body) is retryable —
  a transient network condition.
- Every other ``ValueError`` is NOT retryable.
- HTTP 408 (Request Timeout) is retryable, matching the provider SDKs
  (OpenAI/Anthropic both retry 408).

Spec 091 documents the contract.
"""

from __future__ import annotations

import json
from pathlib import Path

from llmkit.errors import LLMKitProviderError
from llmkit.retry import _decide_retry, _is_retryable

_SRC = Path(__file__).resolve().parent.parent / "src" / "llmkit"


def test_json_decode_error_is_retryable():
    """A 200 body truncated mid-JSON is a transient network condition."""
    err = json.JSONDecodeError("Expecting value", "", 0)
    assert _is_retryable(err) is True
    d = _decide_retry(err, attempt=1, max_retries=3,
                      budget_remaining=10.0, base_wait=1.0)
    assert d.action == "retry"
    assert d.wait > 0


def test_bare_value_error_not_retryable():
    """A bare ValueError is never retried, regardless of its wording.
    The pre-M3 code retried 'model is overloaded' by phrase match; that
    is gone."""
    for msg in (
        "model is overloaded",
        "insufficient capacity for this operation",
        "server is at capacity",
        "temporarily unavailable",
        "rate limit exceeded",
        "queue full",
    ):
        assert _is_retryable(ValueError(msg)) is False, (
            f"bare ValueError({msg!r}) should not be retryable post-M3"
        )


def test_provider_error_408_retryable():
    """HTTP 408 Request Timeout retries (provider-SDK parity)."""
    from llmkit.errors import LLMKitProviderError

    err = LLMKitProviderError("openai", 408, "Request Timeout")
    assert _is_retryable(err) is True
    d = _decide_retry(err, attempt=1, max_retries=3,
                      budget_remaining=10.0, base_wait=1.0)
    assert d.action == "retry"


def test_provider_error_4xx_still_not_retryable():
    """Non-408 4xx stays non-retryable (only 408 and >=500 retry)."""
    from llmkit.errors import LLMKitProviderError

    for status in (400, 402, 403, 404, 409, 413, 422):
        err = LLMKitProviderError("openai", status, f"http {status}")
        assert _is_retryable(err) is False, (
            f"LLMKitProviderError status={status} should not be retryable"
        )


def test_provider_error_5xx_and_none_still_retryable():
    """The pre-existing contract is preserved: >=500 and status=None
    (transport-level) remain retryable."""
    from llmkit.errors import LLMKitProviderError

    for status in (500, 502, 503, 504, 529, None):
        err = LLMKitProviderError("openai", status, f"http {status}")
        assert _is_retryable(err) is True, (
            f"LLMKitProviderError status={status} should be retryable"
        )


def test_phrase_matcher_is_gone_from_source():
    """The phrase-matching machinery must not come back: the tuple and
    its usage are deleted, and no retry branch inspects ``str(err)``."""
    src = (_SRC / "retry.py").read_text(encoding="utf-8")
    assert "_TRANSIENT_VALUE_ERROR_PATTERNS" not in src, (
        "M3 regression: the phrase-matcher tuple is back in retry.py"
    )
    for phrase in ("overloaded", "queue full", "server is at capacity"):
        assert phrase not in src, (
            f"M3 regression: retry phrase {phrase!r} is back in retry.py"
        )
    # No retry branch may lower-case or substring-search the error
    # message to decide retries.
    func_src = src[src.find("def _is_retryable"):]
    func_src = func_src[: func_src.find("\n\n\ndef ")]
    assert ".lower()" not in func_src, (
        "M3 regression: _is_retryable inspects the error message text"
    )
    assert "str(err)" not in func_src, (
        "M3 regression: _is_retryable inspects the error message text"
    )


# --- the permanent ProviderError members stay non-retryable ----

def test_permanent_provider_errors_never_retryable():
    """LLMKitAuthError / LLMKitQuotaError sit under
    LLMKitProviderError ("maybe retry" reading) but are permanent. The
    shipped classifier must keep excluding them; the ProviderError
    docstring names the split. Pinned so a classifier refactor cannot
    silently start resending credentials or quota-burned calls."""
    from llmkit.errors import (
        LLMKitAuthError,
        LLMKitQuotaError,
        LLMKitNotSupportedError,
        LLMKitConfigurationError,
    )
    assert _is_retryable(LLMKitAuthError("p", 401, "bad key")) is False
    assert _is_retryable(LLMKitQuotaError("p", 429, "insufficient_quota")) is False
    assert _is_retryable(LLMKitNotSupportedError("p", None, "no such cap")) is False
    assert _is_retryable(LLMKitConfigurationError("bad setup")) is False


def test_providererror_docstring_names_the_retryability_split():
    """The base class must not promise uniform 'maybe
    retry' without naming the permanent members (the lie-by-omission
    the finding called out)."""
    doc = LLMKitProviderError.__doc__ or ""
    assert "NOT uniform" in doc
    for name in ("LLMKitAuthError", "LLMKitQuotaError"):
        assert name in doc, f"docstring omits the permanent member {name}"
