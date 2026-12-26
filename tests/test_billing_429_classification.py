"""Billing 429 classification tests (spec 090).

Detection is structured-code-first, phrase-second, fail-toward-
retryable. The data lives in each provider's bundled JSON
``error_taxonomy`` block (spec 050); the tests here exercise the
shared base-class algorithm through the real providers and the pure
signal helper.
"""

from __future__ import annotations

import httpx

from llmkit.errors import LLMKitAuthError, LLMKitQuotaError, LLMKitRateLimitError
from llmkit.provider_billing import is_billing_signal


def _resp(body: bytes, status: int = 429) -> httpx.Response:
    return httpx.Response(
        status_code=status,
        request=httpx.Request("POST", "http://x/"),
        content=body,
    )


class TestSignalHelper:
    """Unit tests for is_billing_signal (pure, no I/O)."""

    def test_structured_code_exact_match(self):
        codes = frozenset({"insufficient_quota"})
        assert is_billing_signal("insufficient_quota", "whatever", codes, ()) is True

    def test_structured_code_case_insensitive(self):
        codes = frozenset({"insufficient_quota"})
        assert is_billing_signal("Insufficient_Quota", "", codes, ()) is True

    def test_structured_code_not_substring(self):
        # A code that merely contains a billing word is NOT a match:
        # exact equality is the only safe comparison for machine-
        # readable identifiers.
        codes = frozenset({"insufficient_quota"})
        assert is_billing_signal("quota_exceeded_variant", "", codes, ()) is False

    def test_phrase_match_on_message_field(self):
        phrases = ("insufficient credit",)
        assert is_billing_signal(None, "You have insufficient credit remaining", frozenset(), phrases) is True

    def test_phrase_is_tight_not_bare_word(self):
        # "credit" alone is not in the phrase list, so a message that
        # only mentions the bare word is NOT billing.
        phrases = ("insufficient credit",)
        assert is_billing_signal(None, "Your credit card was declined", frozenset(), phrases) is False

    def test_no_match(self):
        assert is_billing_signal(None, "slow down", frozenset(), ()) is False

    def test_empty_taxonomy_never_matches(self):
        # Gemini-shaped: no codes, no phrases -> always False, i.e.
        # every 429 is LLMKitRateLimitError.
        assert is_billing_signal("RESOURCE_EXHAUSTED", "quota", frozenset(), ()) is False


class TestOpenAI429Billing:
    """OpenAI billing 429s classify via the JSON error_taxonomy."""

    def _provider(self):
        from llmkit.providers.openai import OpenAIProvider
        return OpenAIProvider(api_key="test-key")

    def test_insufficient_quota_code_is_quota_error(self):
        p = self._provider()
        r = _resp(b'{"error": {"code": "insufficient_quota", "message": "out of tokens"}}')
        err = p._http_error(r)
        assert isinstance(err, LLMKitQuotaError)

    def test_credit_balance_exhausted_is_quota_error(self):
        p = self._provider()
        r = _resp(b'{"error": {"code": "credit_balance_exhausted", "message": "x"}}')
        assert isinstance(p._http_error(r), LLMKitQuotaError)

    def test_plain_429_is_rate_limit(self):
        p = self._provider()
        r = _resp(b'{"error": {"code": "rate_limit_exceeded", "message": "slow down"}}')
        assert isinstance(p._http_error(r), LLMKitRateLimitError)

    def test_bare_quota_word_is_rate_limit(self):
        # Regression: a 429 whose message mentions the bare word
        # "quota" or "credit" must NOT become LLMKitQuotaError.
        p = self._provider()
        r = _resp(b'{"error": {"message": "quota window exceeded, retry later"}}')
        assert isinstance(p._http_error(r), LLMKitRateLimitError)

    def test_echoed_billing_in_body_is_rate_limit(self):
        # Regression for the banned raw-body scan: a 429 whose full
        # body (request echo) contains "billing" but whose message
        # field is clean is a rate limit, not billing.
        body = b'{"request": {"prompt": "how do I fix billing on my account"}, "error": {"message": "rate limited"}}'
        p = self._provider()
        assert isinstance(p._http_error(_resp(body)), LLMKitRateLimitError)


class TestAnthropic429Billing:
    """Anthropic billing 429s classify via the JSON error_taxonomy."""

    def _provider(self):
        from llmkit.providers.anthropic import AnthropicProvider
        return AnthropicProvider(api_key="sk-ant")

    def test_billing_limit_error_type_is_quota_error(self):
        p = self._provider()
        r = _resp(b'{"error": {"type": "billing_limit_error", "message": "You\'ve reached your billing limit."}}')
        assert isinstance(p._http_error(r), LLMKitQuotaError)

    def test_over_limit_error_type_is_quota_error(self):
        p = self._provider()
        r = _resp(b'{"error": {"type": "over_limit_error", "message": "Monthly credit limit exceeded."}}')
        assert isinstance(p._http_error(r), LLMKitQuotaError)

    def test_rate_limit_error_type_is_rate_limit(self):
        p = self._provider()
        r = _resp(b'{"error": {"type": "rate_limit_error", "message": "slow down"}}')
        assert isinstance(p._http_error(r), LLMKitRateLimitError)


class TestGemini429RoutesThroughBase:
    """Gemini 429s: RESOURCE_EXHAUSTED is a retryable rate limit, not
    billing."""

    def _provider(self):
        from llmkit.providers.gemini import GeminiProvider
        return GeminiProvider(api_key="test-key")

    def test_resource_exhausted_is_rate_limit(self):
        p = self._provider()
        r = _resp(
            b'{"error": {"status": "RESOURCE_EXHAUSTED", '
            b'"message": "Resource has been exhausted (e.g. check quota)."}}'
        )
        err = p._http_error(r)
        assert isinstance(err, LLMKitRateLimitError)
        assert not isinstance(err, LLMKitQuotaError)

    def test_plain_429_is_rate_limit(self):
        p = self._provider()
        r = _resp(b'{"error": {"status": "UNAVAILABLE", "message": "Too many requests, please try again later."}}')
        assert isinstance(p._http_error(r), LLMKitRateLimitError)


class TestOllama403Billing:
    """Ollama 403 billing: phrase match on the error string field."""

    def _provider(self):
        from llmkit.providers.ollama import OllamaProvider
        return OllamaProvider(base_url="http://x:11434")

    def test_insufficient_credits_phrase_is_quota_error(self):
        p = self._provider()
        r = _resp(b'{"error": "Insufficient credits"}', status=403)
        assert isinstance(p._http_error(r), LLMKitQuotaError)

    def test_plain_403_is_auth(self):
        p = self._provider()
        r = _resp(b'{"error": "forbidden"}', status=403)
        assert isinstance(p._http_error(r), LLMKitAuthError)


class TestNonDictAndMalformedBodies:
    """Malformed bodies never crash and never false-positive."""

    def test_array_body_openai_is_rate_limit(self):
        from llmkit.providers.openai import OpenAIProvider
        p = OpenAIProvider(api_key="test-key")
        r = _resp(b'["billing", "error"]')
        assert isinstance(p._http_error(r), LLMKitRateLimitError)

    def test_bare_string_body_is_rate_limit(self):
        from llmkit.providers.anthropic import AnthropicProvider
        p = AnthropicProvider(api_key="sk-ant")
        r = _resp(b'"billing exhausted"')
        assert isinstance(p._http_error(r), LLMKitRateLimitError)

    def test_unparseable_body_is_rate_limit(self):
        from llmkit.providers.ollama import OllamaProvider
        p = OllamaProvider(base_url="http://x:11434")
        r = _resp(b'not json at all')
        assert isinstance(p._http_error(r), LLMKitRateLimitError)


class Test402Universal:
    """Spec 090 step 1: 402 is LLMKitQuotaError unconditionally, every
    provider, regardless of body."""

    def test_402_openai(self):
        from llmkit.providers.openai import OpenAIProvider
        p = OpenAIProvider(api_key="test-key")
        r = _resp(b'{"error": "Payment required"}', status=402)
        assert isinstance(p._http_error(r), LLMKitQuotaError)

    def test_402_gemini_empty_body(self):
        from llmkit.providers.gemini import GeminiProvider
        p = GeminiProvider(api_key="test-key")
        r = _resp(b"", status=402)
        assert isinstance(p._http_error(r), LLMKitQuotaError)

    def test_402_ollama(self):
        from llmkit.providers.ollama import OllamaProvider
        p = OllamaProvider(base_url="http://x:11434")
        r = _resp(b'{"error": "Payment required"}', status=402)
        assert isinstance(p._http_error(r), LLMKitQuotaError)

    def test_402_anthropic(self):
        from llmkit.providers.anthropic import AnthropicProvider
        p = AnthropicProvider(api_key="sk-ant")
        r = _resp(b"{}", status=402)
        assert isinstance(p._http_error(r), LLMKitQuotaError)


class TestSamplingRejectionLooseMatch:
    """Anthropic's _is_sampling_rejection uses loose phrase matching
    uses param name + loose deprecation phrase, not exact
    full phrases."""

    def _resp(self, text: str) -> httpx.Response:
        return httpx.Response(
            status_code=400,
            request=httpx.Request("POST", "http://x/"),
            text=text,
        )

    def test_original_phrase_still_matches(self):
        from llmkit.providers.anthropic.convert import _is_sampling_rejection
        r = self._resp('`temperature` is deprecated for this model')
        assert _is_sampling_rejection(r) is True

    def test_reworded_has_been_deprecated(self):
        from llmkit.providers.anthropic.convert import _is_sampling_rejection
        r = self._resp('`top_p` has been deprecated')
        assert _is_sampling_rejection(r) is True

    def test_no_longer_supported(self):
        from llmkit.providers.anthropic.convert import _is_sampling_rejection
        r = self._resp('`top_k` is no longer supported')
        assert _is_sampling_rejection(r) is True

    def test_unrecognized_parameter(self):
        from llmkit.providers.anthropic.convert import _is_sampling_rejection
        r = self._resp('unrecognized request argument: temperature')
        assert _is_sampling_rejection(r) is True

    def test_unrelated_400_does_not_match(self):
        from llmkit.providers.anthropic.convert import _is_sampling_rejection
        # A 400 that mentions "deprecated" but no sampling param.
        r = self._resp('the model X is deprecated, use Y')
        assert _is_sampling_rejection(r) is False

    def test_param_without_rejection_phrase(self):
        from llmkit.providers.anthropic.convert import _is_sampling_rejection
        # Mentions temperature but no rejection wording.
        r = self._resp('temperature set to 0.7')
        assert _is_sampling_rejection(r) is False
