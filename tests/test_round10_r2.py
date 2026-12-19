"""Fail-loud bundle check: a broken bundle refuses the load (the
absent-file degrade stays: mock/stub carry no data by design);
bench exit: any failed cell -> nonzero, failures stay data;
cleartext refusal: refuse cleartext http + real key off-loopback,
opt-in kwarg."""

from __future__ import annotations

import pytest

from llmkit import ClientConfig, LLMClient
from llmkit.errors import LLMKitAuthError, LLMKitConfigurationError
from llmkit.model_info import ModelInfoLookup


# --- H9: a broken bundle fails loud ---------------------------------------

def test_corrupt_bundle_raises_loud(monkeypatch):
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": "{ not valid json",
    )
    with pytest.raises(LLMKitConfigurationError, match="openai"):
        ModelInfoLookup("openai").lookup("gpt-4")


def test_schema_violation_raises_loud(monkeypatch):
    import json
    from llmkit.model_info_parse import SCHEMA_VERSION

    bad = json.dumps({
        "schema_version": SCHEMA_VERSION, "provider": "openai",
        "defaults": {}, "bogus_top_level": {"x": 1}, "models": {},
    })
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": bad,
    )
    with pytest.raises(LLMKitConfigurationError, match="openai"):
        ModelInfoLookup("openai").lookup("gpt-4")


def test_absent_bundle_still_degrades():
    # The absent-file degrade is the by-design
    # state for stub-declared providers only. mock now SHIPS an empty
    # bundle (mock_models.json; its models live in providers/mock/data.py),
    # so the degrade contract is exercised through an unregistered key
    # (unregistered keys cannot be built by build_provider -- no bundle
    # expectation).
    lookup = ModelInfoLookup("round16-unregistered-double")
    assert lookup.lookup("anything") is None
    assert lookup.load_succeeded() is False


def test_convert_propagates_a_corrupt_bundle(monkeypatch):
    # The reasoning-flag read must not swallow a broken install.
    from llmkit.providers.openai import convert as conv

    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": "{ not valid json",
    )
    import llmkit.model_info as model_info
    model_info._reset_lookups()
    try:
        with pytest.raises(LLMKitConfigurationError):
            conv._is_reasoning_model("gpt-5")
    finally:
        monkeypatch.undo()
        model_info._reset_lookups()


# --- H24: any failed cell makes the bench nonzero --------------------------

def _mock_client():
    return LLMClient(ClientConfig(
        default_provider="mock", default_model="mock/helmsman",
    ))


def _bench_args(**kw):
    import argparse

    base = {
        "models": ["mock/helmsman"], "prompt": None, "prompt_file": None,
        "prompt_dir": None, "runs": 1, "stream": False, "parallel": 1,
        "json": True, "no_warmup": True, "seed": None,
    }
    base.update(kw)
    return argparse.Namespace(**base)


def test_bench_all_failed_exits_nonzero():
    from llmkit.cli_bench import run_bench
    from llmkit.providers.mock import MockLLMProvider

    client = _mock_client()
    client.swap_provider("mock", MockLLMProvider(
        responses={"complete": LLMKitAuthError("mock", 401, "denied")}))
    assert run_bench(_bench_args(), client) == 1


def test_bench_mixed_failure_nonzero_and_keeps_data(capsys):
    import json

    from llmkit.cli_bench import run_bench
    from llmkit.providers.mock import MockLLMProvider

    client = _mock_client()

    def canned(model, messages, options=None):
        # The provider receives the BARE model id ("navigator"), not
        # the full "mock/navigator" string the client was handed.
        if "navigator" in model:
            return LLMKitAuthError("mock", 401, "denied")
        return None  # fall through to the deterministic default

    client.swap_provider("mock", MockLLMProvider(
        responses={"complete": canned}))
    rc = run_bench(
        _bench_args(models=["mock/helmsman", "mock/navigator"]), client)
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    outcomes = sorted(r["outcome"] for r in report["records"])
    assert outcomes == ["answered", "error"]


def test_bench_all_success_exits_zero():
    from llmkit.cli_bench import run_bench

    assert run_bench(_bench_args(), _mock_client()) == 0
# --- M54: no cleartext keys to non-localhost endpoints ---------------------

def test_remote_cleartext_with_real_key_refused():
    from llmkit.providers.openai import OpenAIProvider

    with pytest.raises(LLMKitConfigurationError, match="allow_insecure_http"):
        OpenAIProvider(api_key="sk-real", base_url="http://remote.example.com")


def test_opt_in_allows_remote_cleartext():
    from llmkit.providers.openai import OpenAIProvider

    p = OpenAIProvider(
        api_key="sk-real", base_url="http://remote.example.com",
        allow_insecure_http=True,
    )
    assert p.base_url == "http://remote.example.com"


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "127.0.9.9"])
def test_loopback_cleartext_never_refused(host):
    from llmkit.providers.openai import OpenAIProvider

    p = OpenAIProvider(api_key="sk-real", base_url=f"http://{host}:8080")
    assert p.base_url.startswith("http://")


# --- the guard must not be dodgeable by spelling -------

def test_urlparse_lowers_scheme_c2_premise_disproven():
    # The C2 finding's bypass (HTTP:// dodges `scheme != "http"`) does
    # NOT reproduce: urlparse lowers the scheme itself. Pinned so a
    # future urllib behavior change re-surfaces here instead of
    # silently weakening the guard below.
    from urllib.parse import urlparse
    assert urlparse("HTTP://remote.example.com").scheme == "http"


def test_uppercase_scheme_cleartext_still_refused():
    # Belt-and-braces: a remote http URL raised through the guard
    # regardless of scheme spelling.
    from llmkit.providers.openai import OpenAIProvider
    with pytest.raises(LLMKitConfigurationError, match="allow_insecure_http"):
        OpenAIProvider(api_key="sk-real", base_url="HTTP://remote.example.com")


@pytest.mark.parametrize("host", ["LOCALHOST", "LocalHost.", "LocalHost"])
def test_case_and_dot_spelled_loopback_admitted(host):
    from llmkit.providers.openai import OpenAIProvider
    # "LocalHost." and "LOCALHOST" are loopback spellings; the guard
    # normalizes (lower + trailing-dot strip) before both admission
    # checks so the loopback contract holds under any spelling.
    p = OpenAIProvider(api_key="sk-real", base_url=f"http://{host}:8080")
    assert p.base_url.startswith("http://")


def test_spelled_up_remote_host_still_refused():
    # Normalization admits only loopback spellings; a remote host
    # spelled oddly is still refused.
    from llmkit.providers.openai import OpenAIProvider
    with pytest.raises(LLMKitConfigurationError, match="allow_insecure_http"):
        OpenAIProvider(api_key="sk-real", base_url="http://REMOTE.Example.COM.")

def test_no_key_cleartext_allowed():
    from llmkit.providers.ollama import OllamaProvider

    p = OllamaProvider(base_url="http://remote.example.com:11434")
    assert p.api_key is None


def test_every_keyed_provider_refuses_cleartext():
    from llmkit.providers.anthropic import AnthropicProvider
    from llmkit.providers.gemini import GeminiProvider
    from llmkit.providers.ollama import OllamaProvider
    from llmkit.providers.vllm import VllmProvider

    cases = [
        (AnthropicProvider, {"api_key": "real", "base_url": "http://h.example.com"}),
        (GeminiProvider, {"api_key": "real", "base_url": "http://h.example.com"}),
        (OllamaProvider, {"api_key": "real", "base_url": "http://h.example.com:11434"}),
        (VllmProvider, {"api_key": "real", "base_url": "http://h.example.com:8001"}),
    ]
    for cls, kw in cases:
        with pytest.raises(LLMKitConfigurationError, match="allow_insecure_http"):
            cls(**kw)


def test_vllm_empty_placeholder_is_not_a_real_key():
    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h.example.com:8001",
                     allow_insecure_http=True)
    assert p.api_key == "EMPTY"
    assert p.base_url.startswith("http://")
