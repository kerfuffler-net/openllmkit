"""THE CLEARTEXT CREDENTIAL GUARD: the loopback check once
admitted any hostname *starting with* '127.' -- DNS names like
127.attacker.example passed, resolving anywhere, receiving a
real API key over plain http. The guard must admit ONLY
literal loopback addresses: the IPv4 127.0.0.0/8 block
(parsed as an IP, never a string prefix) and the IPv6 ::1.
"""
import pytest
from llmkit.errors import LLMKitConfigurationError
from llmkit.security import _refuse_cleartext


def test_pure_loopback_passes():
    _refuse_cleartext("http://127.0.0.1:8080", "sk-real",
                      allow_insecure_http=False)
    _refuse_cleartext("http://127.0.0.2:8080", "sk-real",
                      allow_insecure_http=False)
    _refuse_cleartext("http://[::1]:8080", "sk-real",
                      allow_insecure_http=False)
    _refuse_cleartext("http://localhost:8080", "sk-real",
                      allow_insecure_http=False)
    # the documented vLLM placeholder rides the loopback path
    _refuse_cleartext("http://127.0.0.1:8000/v1", "EMPTY",
                      allow_insecure_http=False)


def test_crafted_dns_prefix_is_refused():
    with pytest.raises(LLMKitConfigurationError,
                       match="cleartext"):
        _refuse_cleartext("http://127.attacker.example/v1",
                          "sk-real", allow_insecure_http=False)


def test_non_loopback_ip_prefix_is_refused():
    with pytest.raises(LLMKitConfigurationError,
                       match="cleartext"):
        _refuse_cleartext("http://127.999.999.999/v1",
                          "sk-real", allow_insecure_http=False)


def test_remote_http_is_refused():
    with pytest.raises(LLMKitConfigurationError,
                       match="cleartext"):
        _refuse_cleartext("http://api.example.com/v1",
                          "sk-real", allow_insecure_http=False)


def test_the_escapes():
    # no key -> nothing at stake
    _refuse_cleartext("http://api.example.com", None,
                      allow_insecure_http=False)
    # the operator names the risk
    _refuse_cleartext("http://api.example.com", "sk-real",
                      allow_insecure_http=True)
    # the vLLM placeholder is NO magic escape: a placeholder that is
    # not a real credential still rides the normal loopback guard on
    # a remote http host
    with pytest.raises(LLMKitConfigurationError, match="cleartext"):
        _refuse_cleartext("http://api.example.com", "EMPTY",
                          allow_insecure_http=False)


def test_allow_insecure_http_is_a_strict_bool():
    """The relaxation is an explicit act, never a truthiness read:
    bool("false") is True, so an env/config string must refuse typed
    instead of silently enabling cleartext."""
    with pytest.raises(LLMKitConfigurationError, match="must be a bool"):
        _refuse_cleartext("http://api.example.com/v1", "sk-real",
                          allow_insecure_http="false")
    with pytest.raises(LLMKitConfigurationError, match="must be a bool"):
        _refuse_cleartext("http://api.example.com/v1", "sk-real",
                          allow_insecure_http=1)


def test_strict_bool_refuses_before_endpoint_logic():
    """The ordering claim: a non-bool confession refuses typed ahead
    of the endpoint law -- even a URL that would fail to parse."""
    with pytest.raises(LLMKitConfigurationError, match="must be a bool"):
        _refuse_cleartext("http://[broken", "sk-real",
                          allow_insecure_http="false")


def test_audit_face_rides_the_strict_bool():
    """The client-seam audit passes the confessed value through raw:
    a non-bool confession refuses there too (one law, both faces)."""
    from llmkit.security import audit_provider_transport

    class _Confess:
        api_key = "sk-real"
        base_url = "http://api.example.com/v1"
        allow_insecure_http = "false"

    with pytest.raises(LLMKitConfigurationError, match="must be a bool"):
        audit_provider_transport(_Confess())
