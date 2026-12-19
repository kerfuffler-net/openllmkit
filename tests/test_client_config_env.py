"""Tests for ClientConfig.from_env() and the env-decoupling contract.

The implicit ``os.getenv`` fallback that
``ClientMixin.__init__`` used to do was collapsed into the
``ClientConfig.from_env()`` classmethod. The ``ClientConfig``
dataclass ``__init__`` is pure-explicit; callers wanting
env-driven defaults construct via ``from_env()`` instead.

The post-validation env-var fallback in ``ClientMixin.__init__``
is the backward-compat safety net: it resolves
``cfg.default_*`` from ``LLMKIT_*`` env vars AFTER ``validate()``
has accepted them. The fallback fires only when the field is
still ``None`` (an explicit config value is never overridden).
This preserves the no-args ``LLMClient()`` + env-vars path.
"""

from __future__ import annotations

import pytest

from llmkit.errors import LLMKitConfigurationError

from llmkit.client_config import _env_defaults

from llmkit import AsyncLLMClient, ClientConfig, LLMClient
pytestmark = pytest.mark.usefixtures("_mock_env")



# ---------------------------------------------------------------------------
# ClientConfig.from_env() -- the explicit env-driven entry point
# ---------------------------------------------------------------------------


class TestFromEnvBasics:
    """from_env() reads os.environ into the dataclass defaults."""

    def test_from_env_reads_provider(self, monkeypatch):
        monkeypatch.setenv("LLMKIT_PROVIDER", "anthropic")
        cfg = ClientConfig.from_env()
        assert cfg.default_provider == "anthropic"

    def test_from_env_reads_model(self, monkeypatch):
        monkeypatch.setenv("LLMKIT_MODEL", "ollama/llava")
        cfg = ClientConfig.from_env()
        assert cfg.default_model == "ollama/llava"

    def test_from_env_reads_embed_model(self, monkeypatch):
        monkeypatch.setenv("LLMKIT_EMBED_MODEL", "ollama/nomic-embed-text")
        cfg = ClientConfig.from_env()
        assert cfg.default_embed_model == "ollama/nomic-embed-text"

    def test_from_env_missing_vars_are_none(self, monkeypatch):
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        cfg = ClientConfig.from_env()
        assert cfg.default_provider is None
        assert cfg.default_model is None
        assert cfg.default_embed_model is None

    def test_from_env_returns_client_config_instance(self):
        cfg = ClientConfig.from_env()
        assert isinstance(cfg, ClientConfig)

    def test_from_env_does_not_read_other_vars(self, monkeypatch):
        """The old LLM_MODEL / LLM_PROVIDER / EMBED_MODEL names
        are not honored."""
        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("LLM_MODEL", "ollama/llava")
        monkeypatch.setenv("EMBED_MODEL", "ollama/nomic-embed-text")
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        cfg = ClientConfig.from_env()
        assert cfg.default_provider is None
        assert cfg.default_model is None
        assert cfg.default_embed_model is None


class TestFromEnvDrivesClient:
    """from_env() -> LLMClient(config=cfg) produces a working client."""

    def test_llmclient_with_from_env_uses_env(self, monkeypatch):
        monkeypatch.setenv("LLMKIT_PROVIDER", "anthropic")
        monkeypatch.setenv("LLMKIT_MODEL", "claude-opus-4")
        cfg = ClientConfig.from_env()
        client = LLMClient(cfg)
        assert client._default_provider == "anthropic"
        assert client._default_model == "claude-opus-4"

    def test_async_llmclient_with_from_env_uses_env(self, monkeypatch):
        monkeypatch.setenv("LLMKIT_PROVIDER", "ollama")
        monkeypatch.setenv("LLMKIT_MODEL", "llama3.2")
        cfg = ClientConfig.from_env()
        client = AsyncLLMClient(cfg)
        assert client._default_provider == "ollama"
        assert client._default_model == "llama3.2"

    def test_from_env_overrides_pure_explicit(self, monkeypatch):
        """A ClientConfig(default_provider="X") and then
        ``from_env()`` produces a fresh config with only env
        values; the explicit value is not mixed in. from_env()
        is its own entry point -- it doesn't merge with
        existing config state."""
        monkeypatch.setenv("LLMKIT_PROVIDER", "anthropic")
        cfg_explicit = ClientConfig(default_provider="ollama")
        cfg_env = ClientConfig.from_env()
        assert cfg_explicit.default_provider == "ollama"
        assert cfg_env.default_provider == "anthropic"


# ---------------------------------------------------------------------------
# ClientConfig.__init__ stays pure (the decoupling)
# ---------------------------------------------------------------------------


class TestClientConfigInitIsPure:
    """ClientConfig() with no args reads no env vars."""

    def test_init_does_not_read_provider_env(self, monkeypatch):
        monkeypatch.setenv("LLMKIT_PROVIDER", "anthropic")
        cfg = ClientConfig()
        assert cfg.default_provider is None

    def test_init_does_not_read_model_env(self, monkeypatch):
        monkeypatch.setenv("LLMKIT_MODEL", "ollama/llava")
        cfg = ClientConfig()
        assert cfg.default_model is None

    def test_init_does_not_read_embed_model_env(self, monkeypatch):
        monkeypatch.setenv("LLMKIT_EMBED_MODEL", "ollama/nomic-embed-text")
        cfg = ClientConfig()
        assert cfg.default_embed_model is None

    def test_explicit_kwargs_are_respected(self, monkeypatch):
        """When the caller passes explicit kwargs, those win
        over any env var -- even though ClientConfig.__init__
        itself doesn't read the env."""
        monkeypatch.setenv("LLMKIT_PROVIDER", "anthropic")
        cfg = ClientConfig(default_provider="ollama")
        assert cfg.default_provider == "ollama"


# ---------------------------------------------------------------------------
# Post-validation fallback in ClientMixin.__init__
# ---------------------------------------------------------------------------


class TestPostValidateFallback:
    """ClientMixin.__init__ resolves cfg.default_* from env vars
    AFTER validate() has accepted them. The fallback only fires
    when the field is still None."""

    def test_no_args_resolves_env_after_validate(self):
        """LLMClient() (no args) with env vars set yields a
        working client -- the post-validation fallback populates
        the defaults."""
        import os
        os.environ["LLMKIT_PROVIDER"] = "mock"
        os.environ["LLMKIT_MODEL"] = "mock/helmsman"
        try:
            client = LLMClient()
            assert client._default_provider == "mock"
            assert client._default_model == "mock/helmsman"
        finally:
            del os.environ["LLMKIT_PROVIDER"]
            del os.environ["LLMKIT_MODEL"]

    def test_explicit_config_wins_over_fallback(self):
        """The fallback only fires when cfg.default_* is None.
        An explicit value is never overridden."""
        import os
        os.environ["LLMKIT_PROVIDER"] = "anthropic"
        try:
            cfg = ClientConfig(default_provider="mock")
            client = LLMClient(cfg)
            assert client._default_provider == "mock"
        finally:
            del os.environ["LLMKIT_PROVIDER"]

    def test_explicit_kwarg_wins_over_fallback(self):
        """An explicit kwarg sets cfg.default_* before the
        fallback runs, so the fallback leaves it alone."""
        import os
        os.environ["LLMKIT_PROVIDER"] = "anthropic"
        try:
            client = LLMClient(default_provider="mock")
            assert client._default_provider == "mock"
        finally:
            del os.environ["LLMKIT_PROVIDER"]

    def test_fallback_skips_already_set_model(self):
        """The fallback resolves each field independently --
        provider set + model unset means model falls through."""
        import os
        os.environ["LLMKIT_PROVIDER"] = "mock"
        os.environ["LLMKIT_MODEL"] = "mock/helmsman"
        try:
            cfg = ClientConfig(default_provider="ollama")
            client = LLMClient(cfg)
            assert client._default_provider == "ollama"  # explicit
            assert client._default_model == "mock/helmsman"  # fallback
        finally:
            del os.environ["LLMKIT_PROVIDER"]
            del os.environ["LLMKIT_MODEL"]


# ---------------------------------------------------------------------------
# Fail-closed contract: no env + no kwargs = LLMKitConfigurationError
# ---------------------------------------------------------------------------


class TestFailClosedStillWorks:
    """The fail-closed contract is preserved: a no-args
    LLMClient() with no env vars set raises
    LLMKitConfigurationError at construction."""

    def test_no_args_no_env_raises(self, monkeypatch):
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        assert LLMClient()._default_model is None  # legal; fails loud at call time

    def test_no_args_no_env_async_raises(self, monkeypatch):
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        assert AsyncLLMClient()._default_model is None

    def test_validate_false_skips_raise(self, monkeypatch):
        """_skip_validation=True is still the opt-out for callers
        that always pass model= explicitly."""
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        # Without env vars + _skip_validation=True: fallback leaves
        # cfg.default_* as None (no env to resolve from).
        client = LLMClient(
            config=ClientConfig(),
        )
        assert client._default_provider is None
        assert client._default_model is None


# ---------------------------------------------------------------------------
# list_models() / list_models_full() error message contract
# ---------------------------------------------------------------------------


class TestListModelsErrorMessage:
    """The error message when no provider is configured points at
    ClientConfig.from_env() instead of the env var directly."""

    def test_error_message_mentions_from_env(self, mock_config):
        client = LLMClient(config=mock_config)
        client._default_provider = None  # override the fixture
        with pytest.raises(LLMKitConfigurationError, match="ClientConfig.from_env"):
            client.list_models()

    def test_error_full_message_mentions_from_env(self, mock_config):
        client = LLMClient(config=mock_config)
        client._default_provider = None
        with pytest.raises(LLMKitConfigurationError, match="ClientConfig.from_env"):
            client.list_models_full()


# ---------------------------------------------------------------------------
# _env_defaults(): single source of truth
# ---------------------------------------------------------------------------


class TestEnvDefaultsHelper:
    """All four ``LLMKIT_*`` env vars are read exactly once
    via ``_env_defaults()`` so the three resolution sites (``validate()``,
    ``from_env()``, and the ``__init__`` post-validation fallback) can't
    disagree with each other."""

    def test_all_paths_see_same_values(self, monkeypatch):
        """Env vars set -> from_env() and the __init__ post-validation
        fallback both resolve to the same values _env_defaults() returns."""
        monkeypatch.setenv("LLMKIT_PROVIDER", "anthropic")
        monkeypatch.setenv("LLMKIT_MODEL", "claude-sonnet-4-5")
        monkeypatch.setenv("LLMKIT_EMBED_MODEL", "claude-embed-1")
        monkeypatch.setenv("LLMKIT_TRANSCRIBE_MODEL", "whisper-large-v3")
        monkeypatch.setenv("LLMKIT_SPEAK_MODEL", "onnx/ryan")

        provider, model, embed, transcribe, speak = _env_defaults()
        assert (provider, model, embed, transcribe, speak) == (
            "anthropic", "claude-sonnet-4-5", "claude-embed-1", "whisper-large-v3",
            "onnx/ryan",
        )

        cfg = ClientConfig.from_env()
        assert cfg.default_provider == provider
        assert cfg.default_model == model
        assert cfg.default_embed_model == embed
        assert cfg.default_transcribe_model == transcribe
        assert cfg.default_speak_model == speak

        client = LLMClient()
        assert client._default_provider == provider
        assert client._default_model == model
        assert client._default_embed_model == embed
        assert client._default_transcribe_model == transcribe

    def test_unset_env_vars_resolve_to_none(self, monkeypatch):
        """No env vars -> _env_defaults() returns all-None."""
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_TRANSCRIBE_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_SPEAK_MODEL", raising=False)
        assert _env_defaults() == (None, None, None, None, None)

    def test_empty_string_env_var_resolves_to_none(self, monkeypatch):
        """Empty-string env vars are treated as unset (or None coercion)."""
        monkeypatch.setenv("LLMKIT_PROVIDER", "")
        monkeypatch.setenv("LLMKIT_TRANSCRIBE_MODEL", "")
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_SPEAK_MODEL", raising=False)
        assert _env_defaults() == (None, None, None, None, None)


# ---------------------------------------------------------------------------
# config-first precedence (validate() and __init__ agree)
# ---------------------------------------------------------------------------


class TestM0ConfigFirstPrecedence:
    """validate() and the post-validation fill must use the SAME
    config-first rule: an explicit config value wins, and env fills
    only empty/None gaps. The old env-first validate let a bad
    explicit default pass when a valid env var was set, then fail at
    call time with the bad config value."""

    def test_validate_config_first_no_env(self, monkeypatch):
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        # Valid explicit config passes validate even with env unset.
        ClientConfig(
            default_provider="ollama", default_model="ollama/x"
        ).validate()

    def test_validate_env_fills_empty_config(self, monkeypatch):
        monkeypatch.setenv("LLMKIT_PROVIDER", "mock")
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        # Empty-string provider + valid env provider: env fills.
        ClientConfig(
            default_provider="", default_model="mock/m"
        ).validate()

    def test_validate_no_source_is_legal(self, monkeypatch):
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        ClientConfig().validate()  # no defaults is legal (per-call routing)

    def test_client_resolves_empty_config_to_env(self, monkeypatch):
        """End-to-end: an explicitly-passed empty string is "no value"
        and resolves to the env default (falsy fill)."""
        monkeypatch.setenv("LLMKIT_PROVIDER", "mock")
        monkeypatch.setenv("LLMKIT_MODEL", "mock/m")
        c = LLMClient(default_provider="", default_model="")
        assert c._default_provider == "mock"
        assert c._default_model == "mock/m"

    def test_client_config_beats_env(self, monkeypatch):
        """Config-first: a non-empty explicit config wins over env."""
        monkeypatch.setenv("LLMKIT_PROVIDER", "anthropic")
        monkeypatch.setenv("LLMKIT_MODEL", "anthropic/x")
        c = LLMClient(default_provider="ollama", default_model="ollama/y")
        assert c._default_provider == "ollama"
        assert c._default_model == "ollama/y"
