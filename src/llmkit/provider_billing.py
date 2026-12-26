"""Billing-error detection (spec 090).

The billing algorithm is a self-contained concern that the base class
uses from ``_http_error`` and that the Ollama provider reuses from its
403 branch. It has no other dependency on the provider module: the
detection reads exactly one provider member (``provider_key``), through
the ``BillingVocabularySource`` protocol -- structural typing, so any
provider or composed mixin carrying the member satisfies it.
"""

from __future__ import annotations

from typing import Protocol

from llmkit.diagnostics import logger as _diag_logger


class BillingVocabularySource(Protocol):
    """The one-member provider face the billing detection reads."""

    provider_key: str

# Debug-log truncation: a bounded log line, never a full error body.
DEBUG_LOG_MAX_CHARS = 200


# -- billing detection (spec 090) --------------------------------------------
#
# Detection is structured-code-first, phrase-second, and fails toward
# retryable: a 429 that matches neither stage of the provider's
# ``error_taxonomy`` (bundled JSON, spec 050) is a ``LLMKitRateLimitError``,
# never a ``LLMKitQuotaError``. No billing identifier is hardcoded in provider
# code -- the structured allowlist and the tight phrase list both come
# from the provider's ``ModelInfoLookup``, and the error-message field
# (never the raw body) is the only text the phrase stage may scan.

def is_billing_signal(
    code: str | None,
    message: str,
    billing_codes: frozenset[str],
    billing_phrases: tuple[str, ...],
) -> bool:
    """Classify one already-extracted (code, message) pair.

    Stage 1: exact (case-insensitive) match of the structured code
    against ``billing_codes``. Stage 2: case-insensitive substring
    match of a tight phrase from ``billing_phrases`` against the
    error-message field only. No raw-body access happens here or in
    any caller -- the extractor hands over the message field, which is
    what the spec permits scanning.
    """
    if code is not None:
        # Both sides fold (the spec's case-insensitive match; the
        # phrase stage folds both the same way).
        codes_l = {c.lower().strip() for c in billing_codes}
        if code.lower().strip() in codes_l:
            return True
    if message:
        msg_l = message.lower()
        for phrase in billing_phrases:
            # Both sides normalize (the code stage folds both; the
            # phrase stage must match a lowercased message the same
            # way).
            if phrase.lower() in msg_l:
                return True
    return False


def _classify_billing_error(
    self: "BillingVocabularySource",
    code: str | None,
    *,
    message: str,
) -> bool:
    """Run the full billing-detection algorithm (spec 090, steps 2-4).

    Takes the already-extracted ``(code, message)`` pair -- the caller
    (the base ``_map_http_error``) runs ``_error_code_and_message``
    exactly once and passes both primitives, so the body is never
    re-parsed here (parse once; re-extracting could parse a single
    error body up to three times). ``code`` is the structured error
    code (or ``None``) and ``message`` is the error-message field
    (never the raw body -- the raw-body ban), so the debug log line
    below cannot leak a raw response body.

    The taxonomy comes from the provider's bundled JSON via the
    instance-cached ``ModelInfoLookup`` (the same lookup the capability
    ladder uses, so no extra file reads on the error path). A match at
    either stage means billing exhaustion. A 429 that matches neither
    is logged at debug level so new billing wording degrades visibly
    instead of silently.
    """
    try:
        from llmkit.model_info import billing_vocabulary
        matched = is_billing_signal(
            code, message,
            *billing_vocabulary(self.provider_key),
        )
    except Exception:
        # Sanctioned rationale: classification must never fail (or
        # wedge billing detection) because the vocabulary read is
        # broken or misconfigured -- the same face the debug logger
        # rides below; any failure here degrades to "not billing".
        matched = False
    if matched:
        return True
    try:
        _diag_logger.debug(
            "unmatched error body (not classified as billing): %r",
            message[:DEBUG_LOG_MAX_CHARS],
        )
    except Exception:
        # Sanctioned rationale: classification must never fail (or
        # wedge billing detection) because the debug logger is broken
        # or misconfigured -- any logging failure is swallowed here
        # by design.
        pass
    return False
