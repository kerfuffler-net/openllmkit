"""Provider error mapping: the HTTP-error concern of the provider contract.

The mixin composes onto ``LLMProvider`` (``llmkit.provider``): body
parsing bounded at the byte cap, extraction of the structured
(code, message) pair exactly once, and the status routing to typed
llmkit errors. Providers override ``_http_error`` for provider
specifics and delegate the routing to ``_map_http_error`` -- the
override seam stays dynamic through the composition, so a provider
override wins over these defaults without naming this module.

The billing taxonomy is data, not code: it loads from the
provider's bundled JSON via the ``ModelInfoLookup`` accessors (the
``BillingVocabularySource`` protocol in ``provider_billing`` is the
one-member provider face the detection reads).
"""

from __future__ import annotations

import httpx
import json
from typing import Any

from llmkit.errors import (
    LLMKitAuthError,
    LLMKitError,
    LLMKitProviderError,
    LLMKitQuotaError,
    LLMKitRateLimitError,
)
from llmkit.provider_billing import _classify_billing_error
from llmkit.transport import ProviderTransport

# The response types live in llmkit.types; this module imports only what
# the error-mapping methods use. The cap's one home is llmkit.errors
# (the exceptions layer applies it at construction); the extraction
# helper applies it to the returned message too -- the returned tuple
# is the capped artifact even when no exception is constructed, and the
# constructor's second application on raise is idempotence.
from llmkit.errors import _cap_error_message

# Bounded error-body parse; every shipped provider's error shapes live
# in the first kilobytes. The single byte home is
# ProviderTransport.ERROR_BODY_MAX_BYTES; this name is its alias.
# The parse is bounded: only the first _RESPONSE_BODY_MAX_BYTES
# bytes are fed to the JSON reader, so a broken or hostile
# endpoint cannot turn every failed call into an unbounded parse
# tree. Shapes past the bound read as ``None`` and the error
# path degrades to the status-line message -- honest
# degradation, not silent success.
_RESPONSE_BODY_MAX_BYTES: int = ProviderTransport.ERROR_BODY_MAX_BYTES


class ProviderErrorMappingHost:
    """The type-only annotation face ``ProviderErrorMapping`` composes onto.

    Bare annotations create no runtime class attribute, so nothing
    shadows the ABC's real members; the concrete class supplies
    every member.
    """

    provider_key: str


class ProviderErrorMapping(ProviderErrorMappingHost):
    """The provider-contract error-mapping mixin (composed by ``LLMProvider``)."""

    def _code_and_message_from_body(
        self, body: Any, status: int
    ) -> tuple[str | None, str]:
        """Extract (structured_code, error_message) from an already-parsed
        provider error body.

        This is the pure body-shape logic, split out from
        :meth:`_error_code_and_message` so a provider override that has
        already read the body once (e.g. Gemini's prompt-block check) can
        reuse it instead of re-parsing ``resp.json()``. ``body`` is the
        decoded top-level object or ``None`` when the body was not JSON;
        ``status`` is the HTTP status used only for the status-line fallback
        message. The message returned is the error-message field, never the
        raw body (the message is scannable, the full body is not).
        """
        code: str | None = None
        err_message = ""
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                # 0 is a real code -- stays; absent or empty string falls back.
                raw_code = err.get("code")
                if raw_code is None or raw_code == "": raw_code = err.get("type")
                # Integer codes stringify (bool, an int subclass, stays unstructured).
                if isinstance(raw_code, int) and not isinstance(raw_code, bool): code = str(raw_code)
                elif isinstance(raw_code, str) and raw_code: code = raw_code
                raw_msg = err.get("message")
                if isinstance(raw_msg, str):
                    err_message = raw_msg
            elif isinstance(err, str):
                # Ollama-style: the whole error is a bare string.
                err_message = err
            elif err is None:
                # Top-level message field (where the provider
                # documents one, e.g. some gateways).
                top_msg = body.get("message")
                if isinstance(top_msg, str):
                    err_message = top_msg
        if not err_message:
            # No recognized message field: the status line is all we
            # have. Never resp.text (banned for the reasons above).
            err_message = f"HTTP {status}"
        err_message = _cap_error_message(err_message)
        return code, err_message

    def _response_body(self, resp: "httpx.Response") -> Any:
        """Parse the error body exactly once (dict/list/scalar or ``None``).

        Centralized so provider overrides read the body one time and share
        it across extraction + their own shape checks. Returns
        ``None`` when the body is not valid JSON.

        The parse is bounded: only the first _RESPONSE_BODY_MAX_BYTES
        bytes are fed to the JSON reader, so a broken or hostile
        endpoint cannot turn every failed call into an unbounded parse
        tree. Shapes past the bound read as ``None`` and the error
        path degrades to the status-line message -- honest
        degradation, not silent success. Separately bounded layers:
        the slice bounds what ``json.loads`` sees; a non-streaming
        response's content is already buffered by the transport
        (httpx holds the full body) -- read-bounding for streamed
        bodies is the transport lane's law, not this hook's.
        """
        try:
            raw = resp.content[:_RESPONSE_BODY_MAX_BYTES]
            return json.loads(raw)
        except (json.JSONDecodeError, ValueError, TypeError, AttributeError,
                RecursionError, httpx.ResponseNotRead):
            # TypeError: a content value the JSON reader refuses
            # (None, a double's sentinel); AttributeError: a body
            # without the .content face at all; RecursionError: a
            # parse tree past the reader's recursion budget;
            # ResponseNotRead: error mapping on a streamed body whose
            # read never completed -- the parse degrades to None, the
            # error path carries the mapped failure it exists for.
            return None

    def _error_code_and_message(
        self, resp: "httpx.Response"
    ) -> tuple[str | None, str]:
        """Extract (structured_code, error_message) from a provider
        error body. Return (None, message) when the provider has no
        structured error code or the body is not a recognized shape.

        Extraction only: this hook contains no billing
        classification logic. It parses the body once via
        :meth:`_response_body` and delegates the shape logic to
        :meth:`_code_and_message_from_body`. The base default handles the
        common shapes -- a JSON object body with an ``error`` object (read
        ``code`` then ``type``) or an ``error`` string, plus a
        top-level ``message`` field where the provider documents one. The
        message returned is the error-message field, never the raw response
        body: the phrase stage of the billing algorithm is only permitted
        to scan it, and full-body substring scanning is banned because
        echoed request payloads can contain billing-like words.
        """
        body = self._response_body(resp)
        return self._code_and_message_from_body(body, resp.status_code)

    def _http_error(
        self, resp: "httpx.Response", *, context: dict[str, Any] | None = None
    ) -> "LLMKitError":
        """Map an HTTP error response to a typed llmkit error.

        Default algorithm (shared by every provider; provider overrides
        extend it for status-specific mappings):

        1. 401 -> LLMKitAuthError.
        2. 403 -> billing detection (the same classifier as 429):
           a match -> LLMKitQuotaError, else LLMKitAuthError.
        3. 402 (Payment Required) -> LLMKitQuotaError unconditionally.
        4. 429 -> billing detection (``_classify_billing_error``):
           structured-code match against the provider's
           ``error_taxonomy.billing_codes``, then tight-phrase match
           against ``billing_phrases``; a match -> LLMKitQuotaError.
        5. A 429 that matched no billing face -> LLMKitRateLimitError
           (fail-toward-retryable).
        6. All other statuses -> LLMKitProviderError.

        The billing taxonomy is data, not code: it loads from the
        provider's bundled JSON via the ``ModelInfoLookup``
        accessors, so changing a provider's billing identifiers is a
        data edit.

        The optional ``context`` kwarg carries per-call state
        (``{"model": ..., "options": ...}``) so a provider override can
        map the error without implicit cross-method state. The base
        template methods (``_do_complete`` / ``_do_acomplete``) and the
        streaming paths pass it explicitly; providers that don't need
        it ignore it.
        """
        status = resp.status_code
        # Error message and billing classification both use the extracted
        # error-message field, never the raw response body: a full-body
        # substring scan can
        # pick up billing-like words echoed from the request payload.
        # Extraction happens exactly once here; the status routing (and the
        # billing-detection call, which takes the extracted primitives)
        # lives in _map_http_error so a provider override that already has
        # (code, message) can delegate without re-parsing the body.
        code, message = self._error_code_and_message(resp)
        return self._map_http_error(status=status, code=code, message=message)

    def _map_http_error(
        self,
        *,
        status: int,
        code: str | None,
        message: str,
    ) -> "LLMKitError":
        """Map already-extracted error primitives to a typed llmkit error.

        Status-routing core of :meth:`_http_error`, split out so a provider
        override that has *already* extracted ``(code, message)`` can
        delegate without the base re-parsing ``resp.json()`` again.
        Internal helper, NOT the seam: providers
        override :meth:`_http_error` for status routing; may delegate here.
        Unchanged default: 401 -> LLMKitAuthError; 402 -> LLMKitQuotaError
        (HTTP semantics); 403 -> billing detection -> LLMKitQuotaError
        else LLMKitAuthError; 429 -> billing detection ->
        LLMKitQuotaError else LLMKitRateLimitError; everything else ->
        LLMKitProviderError.
        """
        if status == 401:
            return LLMKitAuthError(self.provider_key, status, message)
        if status == 403:
            # Billing detection runs on 403 the same as on 429: the
            # classifier decides between the quota face and the plain
            # auth face (spec 060's taxonomy row).
            if _classify_billing_error(self, code, message=message):
                return LLMKitQuotaError(self.provider_key, status, message)
            return LLMKitAuthError(self.provider_key, status, message)
        if status == 402:
            # HTTP-semantics-driven billing: 402 Payment Required is a
            # billing condition on every provider, no body check needed.
            return LLMKitQuotaError(self.provider_key, status, message)
        if status == 429:
            if _classify_billing_error(self, code, message=message):
                return LLMKitQuotaError(self.provider_key, status, message)
            return LLMKitRateLimitError(self.provider_key, status, message)
        return LLMKitProviderError(self.provider_key, status, message)
