"""Exception hierarchy for llmkit.

Caller code is expected to catch ``LLMKitError`` (the base) and decide
whether to surface, retry, or fall back. Specific subclasses are useful
for narrow handling::

    try:
        client.complete(messages, model=model)
    except LLMKitAuthError:
        # re-prompt for key, never retry
        ...
    except LLMKitRateLimitError:
        # back off and retry
        ...
    except LLMKitNotSupportedError as e:
        # pick a different provider
        log.warning("provider %s can't %s: %s", e.provider, e.capability, e.hint)
    except LLMKitRequestError as e:
        # bad input for this call: fix it, do not retry
        ...
    except LLMKitProviderError as e:
        # transient or unknown; maybe retry
        ...
"""

from __future__ import annotations

from typing import Any

class LLMKitError(Exception):
    """Base class for all llmkit errors.

    Every error the client surface raises -- request validation,
    provider/transport errors, malformed responses, configuration,
    JSON -- is a subclass, so ``except LLMKitError`` is the one
    caller catch. The internal parse layers raise ``ValueError`` by
    design (the model-info file readers, the token-density
    calibration loader, the JSON repair rungs); their typed doors
    (the bundle/consumer loading, parse_json) convert to
    ``LLMKitConfigurationError`` / ``LLMKitJsonError`` before the
    exception can cross the surface.
    """


class LLMKitUnavailableError(LLMKitError, NotImplementedError):
    """A registered-but-unimplemented provider was called (the stub surface).

    Deliberately two parents: ``LLMKitError`` keeps the documented
    catch-contract (catch the base, decide whether to surface, retry, or
    fall back) for every error the client surface raises;
    ``NotImplementedError``
    keeps the pin-style ``except NotImplementedError`` and the "not
    implemented yet" meaning that stub call sites and tests read.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


# The longest provider error message kept on an exception. A buggy or hostile
# provider could return a multi-megabyte error.message that would then ride the exception, every
# retry log line and every traceback; the cut is marked. The cap family's one
# home is this errors layer (it applies the cap at construction); the transport
# layer, llmkit.provider and the anthropic SSE parser import the name, and
# the reverse import does not exist.
MAX_ERROR_MESSAGE_CHARS = 2000


def _cap_error_message(message: str) -> str:
    """Apply :data:`MAX_ERROR_MESSAGE_CHARS` to a provider error message.

    One home for the cap: the HTTP error path and the SSE error
    path both read it, so no multi-megabyte message rides into
    the exception, its log lines, or its traceback. The returned
    string never exceeds the cap, except the count-alone face
    where the cap itself is smaller than the count's own text --
    and the marker's dropped-char count is the number of message
    characters actually dropped, the marker's own bytes riding
    outside that count. When the cap is below the marker's width
    the kept slice is empty by construction and the count reports
    characters beyond the cap budget (no honest slice exists).
    """
    if len(message) <= MAX_ERROR_MESSAGE_CHARS:
        return message
    dropped = len(message) - MAX_ERROR_MESSAGE_CHARS
    for _ in range(3):
        marker = f"... [truncated {dropped} chars]"
        keep = MAX_ERROR_MESSAGE_CHARS - len(marker)
        if keep < 1:
            # Cap at or below the marker's own width: no kept slice
            # exists to show; the count alone reports the truth.
            return f"[truncated {dropped} chars]"
        if dropped == len(message) - keep:
            break
        dropped = len(message) - keep
    return message[:keep] + marker


def _render_capped_error_line(prefix: str, message: str) -> str:
    """The rendered exception face: prefix + message, capped once.

    ONE composition home: the prefix rides inside the bound and a
    prefix alone can never push the face past
    MAX_ERROR_MESSAGE_CHARS. When the prefix pushes the composed
    face over the bound the outer cap cuts the tail (the inner
    marker may be sliced and a second marker appended -- bounded
    and honest, the count names what dropped); the construction
    cap on the message payload is a separate, documented law.
    """
    return _cap_error_message(prefix + message)


class LLMKitProviderError(LLMKitError):
    """A provider returned an error response or HTTP failure.

    Carries enough context for the caller to log and decide::

        try:
            client.complete(...)
        except LLMKitProviderError as e:
            log.error("provider=%s status=%s msg=%s", e.provider, e.status, e.message)

    Retryability is declared on the class: the shipped retry
    machinery (:func:`llmkit.retry._is_retryable`) reads the
    ``retryable`` attribute down the MRO -- a declared
    ``True`` / ``False`` wins, and this base's ``None`` derives from
    the status rule (spec 091: status-None transport plus 408/5xx
    retry). A declared True/False wins inside the classifier (the
    declaration is read before every type arm); the retry loops'
    ``_NON_RETRYABLE`` fast-path arm still re-raises its members
    before the classifier. The shipped subclasses declare the classification:
    ``LLMKitAuthError`` and ``LLMKitQuotaError`` never retry;
    ``LLMKitRateLimitError`` and ``LLMKitMalformedResponseError`` do.
    A caller with its own generic "catch ProviderError, retry"
    handler MUST re-check the permanent members first.

    The two message forms are deliberate: ``self.message`` carries the
    raw provider text for loggers, ``str(exc)`` wraps it with the
    ``[provider] [status]`` prefix (when the status is set; the
    status-less transport face renders ``[provider] message``) for
    tracebacks and reprs. Read the one that matches the use in each
    place -- both forms carry one cap at construction and are
    never asserted equal.
    """

    #: The retry classifier's declaration (spec 091): declared
    #: True / False wins; None derives from the status rule.
    retryable: bool | None = None

    def __init__(self, provider: str, status: int | None, message: str) -> None:
        # The message cap is enforced here so a directly-constructed
        # exception carries the same bound as the transport and SSE
        # paths (MAX_ERROR_MESSAGE_CHARS's one home, this module,
        # applies the cap at construction; the raw multi-megabyte face
        # never exists).
        message = _cap_error_message(message)
        self.provider = provider
        self.status = status
        self.message = message
        if status is not None:
            prefix = f"[{provider}] {status} "
        else:
            # No HTTP status (e.g. transport failure before the
            # request reached the server). Render without the
            # status prefix to keep the message readable.
            prefix = f"[{provider}] "
        # The rendered face composes through the ONE render home:
        # prefix + capped message, capped once -- the prefix alone
        # can never push the face past the bound.
        rendered = _render_capped_error_line(prefix, message)
        super().__init__(rendered)

    def __reduce__(self) -> "tuple[type[LLMKitProviderError], tuple[Any, ...]]":
        # The rendered message is derived from three construction
        # inputs: those fields are what reconstruction needs, not the
        # single string the base's args-based path would feed back.
        return (type(self), (self.provider, self.status, self.message))


class LLMKitAuthError(LLMKitProviderError):
    """Provider rejected the credentials (HTTP 401/403)."""

    retryable = False


class LLMKitRateLimitError(LLMKitProviderError):
    """Provider rate-limited the request (HTTP 429 -- transient).

    Providers may or may not include a Retry-After; the caller can
    inspect ``e.message`` for the raw text or, for HTTP-aware errors,
    parse headers upstream.
    """

    retryable = True


class LLMKitQuotaError(LLMKitProviderError):
    """Provider reports an exhausted quota (non-transient).

    Distinct from :class:`LLMKitRateLimitError` because the right caller
    response is different: a rate limit means "back off and retry";
    a quota means "the account is out of tokens, retrying won't
    help until the quota is replenished or the billing issue is
    fixed." OpenAI's 429 ``insufficient_quota`` is the canonical
    case; a 429 whose ``error.type`` matches the provider's bundled
    billing taxonomy also lands here (Anthropic's
    ``billing_limit_error``/``over_limit_error``), so the
    class is not an OpenAI-only face. The base provider also maps HTTP 402
    (Payment Required) to this type unconditionally -- a billing
    state where retrying is equally futile. A 403 whose extracted
    primitives match the provider's billing taxonomy lands here too
    (the classifier runs on 403 the same as on 429).

    Retry semantics: don't retry without operator intervention.
    """

    retryable = False


class LLMKitStreamError(LLMKitProviderError):
    """Error raised during streaming that includes partial text.

    When a streaming call fails mid-flight, the client-level wrapper
    catches the original exception and attaches the
    text that was accumulated before the failure. Callers can access
    ``e.partial_text`` to recover what was already produced.

    ``LLMKitStreamError`` is a subclass of :class:`LLMKitProviderError` so existing
    ``except LLMKitProviderError`` handlers continue to work. Callers that
    want partial text should catch ``LLMKitStreamError`` directly.
    """

    _llmkit_merged_once = False

    def __init__(
        self,
        provider: str,
        status: int | None,
        message: str,
        partial_text: str = "",
    ) -> None:
        # partial_text is CONTENT (the caller's recovery payload), not
        # an error message: it is never capped -- the caller already
        # received every chunk this buffer carries on the wire, so
        # capping the recovery copy protects nothing. The field carries
        # the recovery face whole; MAX_ERROR_MESSAGE_CHARS stays the
        # MESSAGE caps' one home (the provider/status line).
        self.partial_text = partial_text
        super().__init__(provider, status, message)

    def __reduce__(self) -> "tuple[type[LLMKitStreamError], tuple[Any, ...]]":
        return (
            type(self),
            (self.provider, self.status, self.message, self.partial_text),
        )


class LLMKitStreamTimeoutError(LLMKitStreamError):
    """A streaming response stalled: no event arrived within
    ``stream_timeout`` seconds.

    Raised when the per-event read gap between SSE/NDJSON events
    exceeds the configured ``stream_timeout`` (default 900s -- a
    safety net, sized above the 5-10 minute legitimate tool-use
    pauses Anthropic documents). Carries ``partial_text`` so the
    caller can recover what was produced before the stall. First-chunk
    timeouts ride the normal retry loop as
    transport errors; mid-stream timeouts are not retried.
    """

    def __init__(
        self,
        provider: str,
        message: str,
        partial_text: str = "",
    ) -> None:
        super().__init__(provider, None, message, partial_text=partial_text)

    def __reduce__(self) -> "tuple[type[LLMKitStreamError], tuple[Any, ...]]":
        return (
            type(self),
            (self.provider, self.message, self.partial_text),
        )


class LLMKitMalformedResponseError(LLMKitProviderError):
    """A success-status response whose body was malformed or truncated.

    The wire said 200 but the payload could not be parsed as JSON --
    typically a truncated body from a dropped connection. Transient by
    nature: the retry loop retries it like any garbled transmission
    (the classifier's documented JSONDecodeError case, surfaced at the
    transport boundary). A VALID-JSON body with the wrong shape is NOT
    this -- it stays a plain LLMKitProviderError (non-transient).
    """

    retryable = True


class LLMKitConfigurationError(LLMKitError):
    """Client configuration is invalid.

    Raised for invalid configuration values (negative retry settings, malformed
    model-data files, a call that names no model and finds no default). The library
    never silently defaults to the mock provider; callers that want mock pass it
    explicitly (the llmkit CLI does this).
    """

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class LLMKitLifecycleError(LLMKitError):
    """A client was used in the wrong lifecycle state.

    Raised when a closed or closing client is asked for a provider, when a provider is swapped
    into a closing client, and when an async client's sync ``close()`` would leak live async
    resources (use ``await aclose()``). The configuration is fine; the client is in the wrong state.
    """

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class LLMKitJsonError(LLMKitError):
    """Model text could not be turned into a JSON object by ``parse_json``.

    ``rungs`` names the ladder rungs that were tried (``decode``, ``salvage_object``, ``repair``);
    ``diagnosis`` says why it failed (the offending region and the cure), never a blind
    "not valid JSON".
    """

    def __init__(self, message: str, rungs: tuple[str, ...] = (), diagnosis: str = "") -> None:
        self.message = message
        self.rungs = tuple(rungs)
        self.diagnosis = diagnosis
        super().__init__(message)

    def __reduce__(self) -> "tuple[type[LLMKitJsonError], tuple[Any, ...]]":
        return (type(self), (self.message, self.rungs, self.diagnosis))


class LLMKitRequestError(LLMKitError):
    """The input for THIS call is bad: fix the input, do not retry.

    Per-call request validation -- malformed messages, bad option
    values, unknown reasoning levels, bad model strings,
    schema-shape refusals, oversize request content -- is NOT a
    configuration failure.
    Catching this class means "fix your input"; construction,
    install, and config failures keep raising
    :class:`LLMKitConfigurationError` ("fix your setup"). Never
    retried (the retry classifier lists it); the CLI maps it to
    the usage exit code.
    """

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class LLMKitStreamTextOverflowError(LLMKitRequestError):
    """A stream's aggregate text exceeded ``max_stream_text``.

    A caller-policy abort, not a provider fault: the cap guards
    runaway tool-loop streams -- fixing it means raising the cap
    (``max_stream_text``). Carries the accumulated prefix in
    ``partial_text`` (content, never capped); never retried (the
    retry table still names it -- the cap fires identically on
    every attempt).
    """

    def __init__(
        self,
        provider: str,
        message: str,
        partial_text: str = "",
    ) -> None:
        # partial_text is CONTENT (the caller's recovery payload):
        # it is never capped -- the message cap is the message
        # faces' law, the recovery payload is not an error message.
        raw = _cap_error_message(message)
        self.provider = provider
        self.partial_text = partial_text
        super().__init__(
            _render_capped_error_line(f"[{provider}] ", raw))
        self.message = raw

    def __reduce__(self) -> "tuple[type[LLMKitStreamTextOverflowError], tuple[Any, ...]]":
        return (
            type(self),
            (self.provider, self.message, self.partial_text),
        )


class LLMKitRequestTooLargeError(LLMKitRequestError):
    """A request's content exceeds a size cap (an oversize message or audio buffer).

    A runtime content problem, not a configuration problem: the client is configured
    correctly, this particular input is too big. Raised before any wire call.
    """


class LLMKitNotSupportedError(LLMKitError):
    """Provider does not implement this capability.

    Distinct from ``NotImplementedError`` because the user did nothing
    wrong -- the provider just doesn't do embeddings (Anthropic) or
    whatever the missing capability is. The ``hint`` field points to a
    provider that does.
    """

    def __init__(self, provider: str, capability: str, hint: str = "") -> None:
        self.provider = provider
        self.capability = capability
        self.hint = hint
        msg = f"[{provider}] does not support {capability}"
        if hint:
            msg += f" -- {hint}"
        self.message = msg
        super().__init__(msg)

    def __reduce__(self) -> "tuple[type[LLMKitNotSupportedError], tuple[Any, ...]]":
        return (type(self), (self.provider, self.capability, self.hint))


__all__ = [
    "MAX_ERROR_MESSAGE_CHARS",
    "LLMKitError",
    "LLMKitUnavailableError",
    "LLMKitProviderError",
    "LLMKitAuthError",
    "LLMKitRateLimitError",
    "LLMKitQuotaError",
    "LLMKitStreamError",
    "LLMKitStreamTimeoutError",
    "LLMKitStreamTextOverflowError",
    "LLMKitMalformedResponseError",
    "LLMKitConfigurationError",
    "LLMKitLifecycleError",
    "LLMKitJsonError",
    "LLMKitRequestError",
    "LLMKitRequestTooLargeError",
    "LLMKitNotSupportedError",
]
