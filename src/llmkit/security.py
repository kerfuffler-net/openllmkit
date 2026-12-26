"""The provider security guard: one home for the credentialed-call
transport law -- the cleartext-http and scheme refusals every wire
provider obeys, plus the endpointless-credential refusal (a credentialed
provider whose endpoint is not on the recognized ``base_url`` attribute
refuses typed). The law's APPLICATION rides the base allocation seam
(``LLMProvider._init_client``, where every wire provider's ``__init__``
lands); the client seam's audit re-derives the same verdict for
instances swapped past the constructors. This module owns the law's
logic and its shared hostname/loopback helpers."""
import ipaddress
from typing import Any
from urllib.parse import urlparse

from llmkit.errors import LLMKitConfigurationError


def normalized_hostname(base_url: str) -> str:
    """The parsed hostname, lowercased, trailing dots stripped.

    Trailing dots survive urlparse's hostname ("127.0.0.1." would
    defeat ip_address()); this keeps loopback admission spelled any
    way."""
    return (urlparse(base_url).hostname or "").lower().rstrip(".")


def is_loopback_hostname(host: str) -> bool:
    """Loopback admission is BY PARSED IP, never by string prefix: a
    ``host.startswith("127.")`` check admits DNS names like
    127.attacker.example, which resolve anywhere. ``localhost`` and
    any parsed loopback address ride; every other spelling refuses."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _refuse_cleartext(
    base_url: str, api_key: "str | None", *, allow_insecure_http: bool,
) -> None:
    """Refuse a credentialed call to an unworthy endpoint.

    A credential is a supplied ``api_key`` OR a URL-embedded
    ``user:pass`` userinfo pair -- both hand the transport a secret,
    so both face the same two laws: refuse any non-HTTP(S) scheme,
    and refuse cleartext http to a non-loopback endpoint. Local
    deployments are untouched; a no-key, no-userinfo endpoint is
    untouched; ``allow_insecure_http=True`` relaxes the cleartext-http
    refusal only -- it never admits a non-HTTP(S) scheme (only http
    and https can carry the LLM API). ``allow_insecure_http`` is a
    strict bool: any other value refuses typed here (every
    application face passes the raw confessed value) -- ahead of
    the early returns below.
    """
    # The relaxation is an explicit act: a strict bool, never a
    # truthiness read (bool("false") is True -- an env/config string
    # must refuse typed, not silently enable cleartext).
    if not isinstance(allow_insecure_http, bool):
        raise LLMKitConfigurationError(
            "allow_insecure_http must be a bool (True relaxes the "
            f"cleartext-http refusal), got {allow_insecure_http!r}"
        )
    try:
        parsed = urlparse(base_url)
    except ValueError as e:
        # A malformed authority (e.g. a broken IPv6 bracket form)
        # raises before the scheme reads below: the same typed
        # refusal every bad base_url gets, never a bare ValueError
        # from the security guard.
        raise LLMKitConfigurationError(
            f"base_url {base_url!r} does not parse: {e}") from e
    scheme = parsed.scheme.lower()
    # No key, no userinfo: nothing at stake -- the endpoint is
    # untouched, on any scheme (the scheme law below is a
    # credentialed-call law).
    if not api_key and not (parsed.username or parsed.password):
        return
    # only http and https carry the LLM API: any other scheme on a
    # credentialed call is a caller error.
    if scheme not in ("http", "https"):
        raise LLMKitConfigurationError(
            f"base_url scheme {scheme!r} is not a valid LLM API "
            "scheme; use http(s)."
        )
    if scheme == "https":
        return
    if allow_insecure_http:
        # The operator named the cleartext risk for an http
        # endpoint; the scheme law above already ran.
        return
    # urlparse LOWERS the scheme itself, so an uppercase scheme
    # cannot bypass the check; the helpers own the hostname
    # normalization and the loopback admission.
    host = normalized_hostname(base_url)
    if is_loopback_hostname(host):
        return
    raise LLMKitConfigurationError(
        f"refusing to send the API key over cleartext http to "
        f"{host!r}: pass allow_insecure_http=True to accept the "
        f"risk, or use https."
    )


def audit_provider_transport(provider: Any) -> None:
    """Re-run the credentialed-call transport law over a BUILT provider.

    The client seam's default-on audit: a provider's constructor
    applies the guard where its base_url resolves, but an instance
    also reaches the client cache past that construction face (a
    direct swap). The audit re-derives the verdict from the
    provider's own stored facts -- ``base_url``, ``api_key``, and
    the provider's ``allow_insecure_http`` confession (its cleartext
    relaxation, if any, was an explicit constructor choice). Same
    law, same typed refusal: the constructors' guard cannot be
    bypassed by skipping the constructors. A credentialed provider
    whose ``base_url`` is absent refuses typed here as well; a
    provider with no string ``api_key`` carries no credential and
    passes. A guardless registry member the caller cannot fix at its
    own constructor rides the client's opt-out:
    ``ClientConfig(enforce_transport_audit=False)``.
    """
    api_key = getattr(provider, "api_key", None)
    base_url = getattr(provider, "base_url", None)
    if isinstance(base_url, str) and base_url:
        _refuse_cleartext(
            base_url,
            api_key,
            allow_insecure_http=getattr(provider, "allow_insecure_http", False),
        )
    elif isinstance(api_key, str) and api_key:
        # The checked contract: a credential is a non-empty string
        # api_key. A credentialed provider whose endpoint is not on the
        # recognized attribute is refused typed -- the guard cannot
        # verify a credentialed call whose endpoint it cannot read. An
        # api_key that is absent or not a string carries no recognized
        # credential and passes.
        raise LLMKitConfigurationError(
            f"{type(provider).__name__}: carries an api_key but no "
            "recognized base_url; the transport guard cannot verify a "
            "credentialed endpoint that is not on the recognized "
            "attribute."
        )
