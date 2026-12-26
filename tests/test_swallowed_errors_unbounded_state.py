"""swallowed errors and unbounded state are refused."""

import httpx
import pytest
import respx

from llmkit.errors import LLMKitConfigurationError, LLMKitProviderError
from llmkit.model_resolve import resolve
from llmkit.providers.ollama.provider import OllamaProvider


# -- resolve(): the transport/decode net degrades; bugs and kill
# switches propagate -------------------------------------------------------

def test_resolve_lets_programming_errors_propagate():
    # The narrowed net: a bug-shaped hook error surfaces as raised --
    # the degrade face must not hide a programming bug as stale
    # metadata.
    def buggy_hook(mid):
        raise TypeError("coding bug in the hook")
    with pytest.raises(TypeError):
        resolve("openai", "anything", fetch_hook=buggy_hook)


def test_resolve_degrades_on_typed_family_hook_exceptions():
    # The typed transport/decode net degrades: a transport-family
    # error rides the bundled/consumer rungs, never escapes.
    def transport_hook(mid):
        raise OSError("transport down")
    # A known id: the degrade path is observed (the bundled row
    # answers), not vacuously true through a None.
    r = resolve("openai", "gpt-5", fetch_hook=transport_hook)
    assert r is not None and r.source != "live"


def test_resolve_lets_base_exceptions_propagate():
    def killer_hook(mid):
        raise KeyboardInterrupt("caller abort")
    with pytest.raises(KeyboardInterrupt):
        resolve("openai", "anything", fetch_hook=killer_hook)


def test_resolve_still_degrades_on_provider_error():
    def down_hook(mid):
        raise LLMKitProviderError("openai", 503, "server down")
    r = resolve("openai", "gpt-5", fetch_hook=down_hook)
    assert r is not None and r.source != "live"


# -- bad OLLAMA_SHOW_CONCURRENCY is a typed config error ---

def test_bad_show_concurrency_env_is_typed_config_error(monkeypatch):
    monkeypatch.setenv("OLLAMA_SHOW_CONCURRENCY", "lots")
    with pytest.raises(LLMKitConfigurationError, match="lots"):
        OllamaProvider(base_url="http://x:11434")


# -- the show-info cache is bounded ------------------------

@respx.mock
def test_show_info_cache_is_bounded():
    respx.post("http://x:11434/api/show").mock(
        return_value=httpx.Response(200, json={"details": {}, "model_info": {}}))
    p = OllamaProvider(base_url="http://x:11434")
    for i in range(300):
        p.fetch_model_info(f"m{i}")
    assert len(p._show_info_cache) <= 256


# -- a persistent load failure warns ONCE, not per lookup ---

def test_persistent_load_failure_warns_once(monkeypatch, caplog):
    import logging
    import pytest
    from llmkit.model_info import ModelInfoLookup, _provider_declares_stub
    from llmkit.errors import LLMKitConfigurationError
    from llmkit.providers.stub import StubProvider
    from llmkit import providers as _provs
    # The ABSENT-file degrade (warn-once, retry next call) is the
    # by-design state ONLY for stub-declared providers. An implemented
    # provider (openai) with a missing bundle FAILS LOUD -- the
    # corrupt-file sibling.
    assert not _provider_declares_stub("openai")
    monkeypatch.setattr("llmkit.model_info.Path.read_text",
                        lambda self, encoding="utf-8": (_ for _ in ()).throw(FileNotFoundError("gone")))
    lookup = ModelInfoLookup("openai")
    with pytest.raises(LLMKitConfigurationError, match="MISSING"):
        lookup.lookup("gpt-4")

    # Stub side keeps the old contract: warn once per distinct error.
    _provs._populate_registry()
    _provs.PROVIDER_REGISTRY["dp2stub"] = StubProvider
    try:
        lookup2 = ModelInfoLookup("dp2stub")
        with caplog.at_level(logging.WARNING, logger="llmkit.model_info"):
            for _ in range(5):
                lookup2.lookup("whatever")
        msgs = [r for r in caplog.records if "could not load" in r.message]
        assert len(msgs) == 1
    finally:
        _provs.PROVIDER_REGISTRY.pop("dp2stub", None)


# -- list_models_full logs a failed /api/show, never silent -

@respx.mock
def test_list_models_full_logs_show_failures(caplog):
    import logging
    respx.get("http://x:11434/api/tags").mock(
        return_value=httpx.Response(200, json={"models": [{"name": "m1"}]}))
    respx.post("http://x:11434/api/show").mock(
        return_value=httpx.Response(500, json={"error": "boom"}))
    p = OllamaProvider(base_url="http://x:11434")
    with caplog.at_level(logging.WARNING):
        p.list_models_full()
    assert any("m1" in r.message and "show" in r.message.lower()
               for r in caplog.records)


@respx.mock
def test_show_cache_hands_out_private_copies():
    route = respx.post("http://x:11434/api/show").mock(
        return_value=httpx.Response(200, json={"details": {}, "model_info": {}}))
    p = OllamaProvider(base_url="http://x:11434")
    a = p.fetch_model_info("m1")
    b = p.fetch_model_info("m1")
    # The private-copy law: value-equal on the cache hit, each
    # caller owns its rows -- the cache never leaks its instances.
    assert a == b
    assert a is not b
    assert a.capabilities is not b.capabilities
    cached = p._show_info_cache["m1"]
    assert a is not cached
    a.capabilities["poison"] = True
    c = p.fetch_model_info("m1")
    assert "poison" not in c.capabilities
    assert route.call_count == 1


def test_mock_provider_gets_the_by_design_no_bundle_degrade(monkeypatch, caplog):
    import logging

    from llmkit.model_info import ModelInfoLookup, _provider_declares_stub
    # The mock declares trusts_unknown_models -- a provider that
    # validates model names itself -- so its ABSENT bundle is the
    # by-design degrade (warn-once, retry next call), not a
    # broken install.
    assert _provider_declares_stub("mock")
    monkeypatch.setattr("llmkit.model_info.Path.read_text",
                        lambda self, encoding="utf-8": (_ for _ in ()).throw(FileNotFoundError("gone")))
    lookup = ModelInfoLookup("mock")
    with caplog.at_level(logging.WARNING, logger="llmkit.model_info"):
        for _ in range(5):
            lookup.lookup("whatever")
    msgs = [r for r in caplog.records if "could not load" in r.message]
    assert len(msgs) == 1
