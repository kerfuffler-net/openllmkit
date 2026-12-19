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
