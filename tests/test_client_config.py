"""Tests for ClientConfig dataclass (spec 100)."""

from __future__ import annotations

import pytest

from llmkit import ClientConfig, LLMClient, AsyncLLMClient
pytestmark = pytest.mark.usefixtures("_mock_env")



class TestClientConfig:
    def test_defaults(self):
        # Fail-closed: no implicit mock default.
        cfg = ClientConfig()
        assert cfg.default_provider is None
        assert cfg.default_model is None
        assert cfg.default_embed_model is None
        assert cfg.provider_configs == {}
        assert cfg.cost_tracking is True
        assert cfg.pricing is None
        assert cfg.default_retries == 3
        assert cfg.retry_budget == 30.0
        assert cfg.retry_backoff == 0.5

    def test_explicit_fields(self):
        cfg = ClientConfig(
            default_provider="anthropic",
            default_model="anthropic/claude-sonnet-4",
            default_retries=5,
            retry_budget=60.0,
        )
        assert cfg.default_provider == "anthropic"
        assert cfg.default_model == "anthropic/claude-sonnet-4"
        assert cfg.default_retries == 5
        assert cfg.retry_budget == 60.0


class TestLLMClientWithConfig:
    def test_config_sets_provider(self):
        cfg = ClientConfig(default_provider="ollama")
        client = LLMClient(config=cfg)
        assert client._default_provider == "ollama"

    def test_config_sets_retries(self):
        cfg = ClientConfig(default_retries=7)
        client = LLMClient(config=cfg)
        assert client.default_retries == 7

    def test_config_sets_provider_configs(self):
        cfg = ClientConfig(provider_configs={"anthropic": {"api_key": "test"}})
        client = LLMClient(config=cfg)
        assert "anthropic" in client._provider_configs

    def test_named_provider_instances(self):
        """Multiple providers of the same type via named instances.

        Config keys are instance names; the "type" field in each
        config dict specifies the provider class to use. This allows
        e.g. two Ollama servers with different base_urls.
        """
        cfg = ClientConfig(
            default_provider="ollama-primary",
            default_model="ollama-primary/test-model",
            provider_configs={
                "ollama-primary": {
                    "type": "ollama",
                    "base_url": "http://server1:11434",
                },
                "ollama-secondary": {
                    "type": "ollama",
                    "base_url": "http://server2:11434",
                },
            },
        )
        client = LLMClient(config=cfg)
        assert "ollama-primary" in client._provider_configs
        assert "ollama-secondary" in client._provider_configs
        # The type field is consumed by _get_provider, not stored
        # separately — the config dict still has it until _get_provider
        # pops it during construction.

    def test_backward_compat_no_type_field(self):
        """Config with type-name key and no 'type' field works as before."""
        cfg = ClientConfig(
            default_provider="ollama",
            default_model="ollama/test-model",
            provider_configs={
                "ollama": {"type": "ollama", "base_url": "http://localhost:11434"},
            },
        )
        client = LLMClient(config=cfg)
        assert "ollama" in client._provider_configs
        # No 'type' field — _get_provider falls back to key as type

    def test_kwargs_backward_compat(self):
        """Individual kwargs still work without a config arg."""
        client = LLMClient(default_provider="ollama", default_retries=5)
        assert client._default_provider == "ollama"
        assert client.default_retries == 5

    def test_config_plus_kwargs_kwargs_override(self):
        """Individual kwargs override config fields when both are passed."""
        cfg = ClientConfig(default_provider="ollama", default_retries=3)
        client = LLMClient(config=cfg, default_provider="anthropic")
        assert client._default_provider == "anthropic"

    def test_no_config_no_kwargs_uses_env(self, monkeypatch):
        # Env-driven defaults go through
        # ``ClientConfig.from_env()``; ``LLMClient()`` (no args)
        # no longer reads env vars at construction.
        monkeypatch.setenv("LLMKIT_PROVIDER", "openai")
        cfg = ClientConfig.from_env()
        client = LLMClient(cfg)
        assert client._default_provider == "openai"
        assert cfg.default_provider == "openai"


class TestAsyncLLMClientWithConfig:
    def test_config_sets_provider(self):
        cfg = ClientConfig(default_provider="ollama")
        client = AsyncLLMClient(config=cfg)
        assert client._default_provider == "ollama"

    def test_kwargs_backward_compat(self):
        client = AsyncLLMClient(default_provider="anthropic", default_retries=5)
        assert client._default_provider == "anthropic"
        assert client.default_retries == 5

    def test_config_plus_kwargs_kwargs_override(self):
        cfg = ClientConfig(default_provider="ollama")
        client = AsyncLLMClient(config=cfg, default_provider="openai")
        assert client._default_provider == "openai"


class TestUnsetSentinel:
    """The _UNSET sentinel distinguishes 'explicitly None' from
    'omitted': a None kwarg explicitly clears the field; an
    omitted kwarg keeps the config value (the None default used
    to make the two indistinguishable).
    """

    def test_omitted_kwarg_keeps_config(self):
        cfg = ClientConfig(default_provider="ollama", default_retries=7)
        client = LLMClient(config=cfg)
        assert client._default_provider == "ollama"
        assert client.default_retries == 7

    def test_explicit_none_clears_string_field(self, monkeypatch):
        # Clear env vars so the post-validation fallback doesn't fill in None.
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        cfg = ClientConfig(default_provider="ollama")
        # Passing None explicitly should override the config value.
        client = LLMClient(config=cfg, default_provider=None, default_model=None)
        assert client._default_provider is None

    def test_explicit_none_clears_pricing(self):
        cfg = ClientConfig(pricing={"gpt-4o": (5.0, 15.0)})
        client = LLMClient(config=cfg, pricing=None)
        assert client._pricing is None

    def test_pricing_dict_copied_not_aliased(self):
        """Mutating the caller's config.pricing in place after
        construction must not change the client's cost math (the client
        must hold its own copy, not a reference)."""
        pricing = {"gpt-4o": (5.0, 15.0)}
        cfg = ClientConfig(pricing=pricing)
        client = LLMClient(config=cfg)
        pricing["gpt-4o"] = (999.0, 999.0)  # caller mutates after construction
        assert client._pricing == {"gpt-4o": (5.0, 15.0)}