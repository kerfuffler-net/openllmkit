"""The provider security guard: one home for the credentialed-call
transport law -- the cleartext-http and scheme refusals every concrete
provider applies where its base_url resolution composes."""
import ipaddress
from typing import Any
from urllib.parse import urlparse

from llmkit.errors import LLMKitConfigurationError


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
    and https can carry the LLM API).
    """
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
    # cannot bypass the check. Trailing dots survive urlparse's
    # hostname ("127.0.0.1." would defeat ip_address()); the
    # .lower()/rstrip() normalization below keeps loopback
    # admission spelled any way. Normalize before both checks.
    host = (parsed.hostname or "").lower().rstrip(".")
    # Loopback admission is BY PARSED IP, never by string
    # prefix: a `host.startswith("127.")` string-prefix
    # check admits DNS names like 127.attacker.example,
    # which resolve anywhere.
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        addr = None
    if addr is not None and addr.is_loopback:
        return
    if host == "localhost":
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
    bypassed by skipping the constructors. A guardless registry
    member the caller cannot fix at its own constructor rides the
    client's opt-out: ``ClientConfig(enforce_transport_audit=False)``.
    """
    base_url = getattr(provider, "base_url", None)
    if not isinstance(base_url, str) or not base_url:
        # No facts to audit (a stub or a bare test double): no
        # credential at stake, no verdict.
        return
    _refuse_cleartext(
        base_url,
        getattr(provider, "api_key", None),
        allow_insecure_http=bool(
            getattr(provider, "allow_insecure_http", False)
        ),
    )
