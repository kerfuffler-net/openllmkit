"""Batch F red pins: the two small CLI cuts.
High 11: cli_bench must not reach into a private name of cli.py.
High 12: one shared capability-check helper (print + usage exit)."""

import llmkit.cli as cli_mod
from llmkit import cli_client


def test_build_client_tracked_is_public_and_private_name_is_gone():
    assert callable(cli_client.build_client_tracked)
    assert not hasattr(cli_mod, "_build_client_tracked")


def test_cli_bench_uses_the_public_name():
    import inspect
    import llmkit.cli_bench as b
    src = inspect.getsource(b)
    assert "_build_client_tracked" not in src
    # The builder is handed in by cli.py; cli_bench never imports the cli module
    assert "from llmkit.cli import" not in src


def test_require_capability_prints_and_returns_false(monkeypatch, capsys):
    monkeypatch.setattr(cli_client, "check_model_capability",
                        lambda model, cap, client: (False, "nope"))
    assert cli_client.require_capability("m", "complete", object()) is False
    assert "Error: nope" in capsys.readouterr().err


def test_require_capability_true_is_silent(monkeypatch, capsys):
    monkeypatch.setattr(cli_client, "check_model_capability",
                        lambda model, cap, client: (True, ""))
    assert cli_client.require_capability("m", "complete", object()) is True
    assert capsys.readouterr().err == ""


# -- High 7: Gemini single-text embed flows through the orchestrator ----

def test_gemini_single_embed_uses_do_embed(monkeypatch):
    from llmkit.providers.gemini import GeminiProvider
    p = GeminiProvider(api_key="k")
    seen = {}

    def fake_do_embed(model, texts, **kw):
        seen["url"] = kw["url"]
        return [[0.0]]

    monkeypatch.setattr(p, "_do_embed", fake_do_embed)
    p.embed("gemini-embedding-001", ["one"])
    assert seen["url"].endswith(":embedContent")
    assert not hasattr(p, "_embed_single")


# -- High 2: the pricing seam imports pricing at module level, no lazy import --

def test_client_imports_pricing_at_module_level():
    import inspect
    import llmkit.client.usage as c
    src = inspect.getsource(c)
    assert "from llmkit import pricing as _pricing" in src.split("class ", 1)[0]
    assert src.count("from llmkit import pricing as _pricing") == 1


# -- Low 19: capabilities_lines takes only the info it renders ----------

def test_capabilities_lines_takes_only_info():
    import inspect
    from llmkit.cli_helpers.capability import capabilities_lines
    assert list(inspect.signature(capabilities_lines).parameters) == ["info"]


# -- Medium 40: one usage-dict builder for stream and non-stream -------

def test_ollama_usage_helper_is_shared():
    import inspect
    from llmkit.providers.ollama import convert, payload
    assert callable(convert._ollama_usage)
    assert convert._ollama_usage({}) is None
    u = convert._ollama_usage({"prompt_eval_count": 3, "eval_count": 4,
                               "prompt_eval_cached_count": 1})
    assert u["input_tokens"] == 3 and u["output_tokens"] == 4
    assert u["cached_input_tokens"] == 1
    assert u["reasoning_tokens"] is None
    assert '"cache_creation_input_tokens"' not in inspect.getsource(payload)


# -- Medium 31: table-driven provider-config builder -------------------

def _ns(**kw):
    base = dict(ollama_base_url=None, anthropic_base_url=None,
                openai_base_url=None, openai_organization=None,
                gemini_base_url=None, stream_timeout=None)
    base.update(kw)
    from llmkit.cli_options import ProviderOptions
    return ProviderOptions(**base)


def test_provider_configs_empty_when_no_flags():
    assert cli_client._provider_configs(_ns()) == {}


def test_provider_configs_merge_openai_flags():
    cfg = cli_client._provider_configs(
        _ns(openai_base_url="http://o", openai_organization="org"))
    assert cfg == {"openai": {"type": "openai", "base_url": "http://o",
                              "organization": "org"}}


def test_provider_configs_each_base_url_flag():
    cfg = cli_client._provider_configs(_ns(
        ollama_base_url="http://a", anthropic_base_url="http://b",
        gemini_base_url="http://c"))
    assert cfg["ollama"] == {"type": "ollama", "base_url": "http://a"}
    assert cfg["anthropic"] == {"type": "anthropic", "base_url": "http://b"}
    assert cfg["gemini"] == {"type": "gemini", "base_url": "http://c"}


def test_provider_configs_stream_timeout_applies_to_real_providers_only():
    cfg = cli_client._provider_configs(_ns(stream_timeout=5.0))
    assert "mock" not in cfg
    assert cfg and all(v["stream_timeout"] == 5.0 for v in cfg.values())
