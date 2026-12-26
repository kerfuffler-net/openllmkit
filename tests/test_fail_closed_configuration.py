"""Fail-closed configuration tests.

The library refuses a silent mock-provider default: a
misconfigured environment (no provider, no model) raises
``LLMKitConfigurationError`` at construction.

These tests pin the fail-closed contract:
- No provider + no env var = raise at construction.
- No model + no env var = raise at construction.
- Explicit kwarg/config = no raise.
- Env var = no raise (and does NOT override explicit kwarg).
- _skip_validation=True = opt out (no raise even with no defaults).
- CLI passes mock explicitly (not a library default).
"""

from __future__ import annotations

import os

import pytest

from llmkit import AsyncLLMClient, ClientConfig, LLMClient
from llmkit.errors import LLMKitConfigurationError


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    """Clear the session _mock_env vars so each test controls the
    environment explicitly."""
    monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
    monkeypatch.delenv("LLMKIT_MODEL", raising=False)
    monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)


class TestFailClosedConstruction:
    """Construction-time validation (the core fail-closed contract)."""

    def test_no_provider_is_legal_and_fails_at_call_time(self):
        from llmkit import Message, Role
        with pytest.raises(LLMKitConfigurationError, match="No model specified"):
            LLMClient().complete([Message(Role.USER, "hi")])

    def test_no_model_is_legal_and_fails_at_call_time(self):
        from llmkit import Message, Role
        client = LLMClient(default_provider="mock")
        with pytest.raises(LLMKitConfigurationError):
            client.complete([Message(Role.USER, "hi")])

    def test_explicit_provider_and_model_ok(self):
        client = LLMClient(default_provider="mock", default_model="mock/helmsman")
        assert client._default_provider == "mock"
        assert client._default_model == "mock/helmsman"

    def test_explicit_provider_and_model_async_ok(self):
        client = AsyncLLMClient(default_provider="mock", default_model="mock/helmsman")
        assert client._default_provider == "mock"
        assert client._default_model == "mock/helmsman"

    def test_config_explicit_ok(self):
        cfg = ClientConfig(default_provider="ollama", default_model="llama3.2")
        client = LLMClient(config=cfg)
        assert client._default_provider == "ollama"
        assert client._default_model == "llama3.2"

    def test_env_var_provider_ok(self):
        # Env-driven defaults go through
        # ``ClientConfig.from_env()``. ``LLMClient()`` (no args)
        # no longer reads env vars at construction -- the
        # dataclass ``__init__`` is pure-explicit. ``validate()``
        # still consults the env vars (fail-closed gate); the
        # post-validation fallback in ``ClientMixin.__init__``
        # then resolves any remaining ``None`` fields in
        # ``cfg.default_*`` from the env vars the gate just
        # accepted. The recommended env-driven path is via
        # ``from_env()``; the post-validation fallback is the
        # documented backward-compat safety net.
        os.environ["LLMKIT_PROVIDER"] = "anthropic"
        os.environ["LLMKIT_MODEL"] = "claude-opus-4"
        try:
            cfg = ClientConfig.from_env()
            client = LLMClient(cfg)
            assert client._default_provider == "anthropic"
            assert client._default_model == "claude-opus-4"
            assert cfg.default_provider == "anthropic"
            assert cfg.default_model == "claude-opus-4"
        finally:
            del os.environ["LLMKIT_PROVIDER"]
            del os.environ["LLMKIT_MODEL"]

    def test_explicit_kwarg_wins_over_env(self):
        """The old `or` made the env var win over an explicit
        kwarg. Now the kwarg wins."""
        os.environ["LLMKIT_PROVIDER"] = "anthropic"
        os.environ["LLMKIT_MODEL"] = "claude-opus-4"
        try:
            client = LLMClient(default_provider="mock", default_model="mock/helmsman")
            assert client._default_provider == "mock"
            assert client._default_model == "mock/helmsman"
        finally:
            del os.environ["LLMKIT_PROVIDER"]
            del os.environ["LLMKIT_MODEL"]

    def test_config_value_wins_over_env(self):
        """An explicit ClientConfig value wins over the env var."""
        os.environ["LLMKIT_PROVIDER"] = "anthropic"
        os.environ["LLMKIT_MODEL"] = "claude-opus-4"
        try:
            cfg = ClientConfig(default_provider="ollama", default_model="llama3.2")
            client = LLMClient(config=cfg)
            assert client._default_provider == "ollama"
            assert client._default_model == "llama3.2"
        finally:
            del os.environ["LLMKIT_PROVIDER"]
            del os.environ["LLMKIT_MODEL"]

    def test_validate_false_opt_out(self):
        """_skip_validation=True lets a no-default client be constructed
        (for callers that always pass model= explicitly)."""
        client = LLMClient(
            config=ClientConfig(
                default_provider=None,
                default_model=None,
                default_embed_model=None,
            ),
        )
        assert client._default_provider is None
        assert client._default_model is None

    def test_validate_false_async_opt_out(self):
        client = AsyncLLMClient(
            config=ClientConfig(
                default_provider=None,
                default_model=None,
                default_embed_model=None,
            ),
        )
        assert client._default_provider is None

    def test_validate_false_no_env_resolution(self):
        """``_skip_validation=True`` skips the raise; ``ClientMixin.__init__``
        then runs the post-validation env-var fallback that
        populates ``cfg.default_*`` from the ``LLMKIT_*`` env
        vars (if still ``None``). The previous ``or os.getenv(...)``
        fallback fired before validation; the move to
        after ``validate()`` means it cannot silently shadow an
        explicit config value the fail-closed gate just rejected.

        The post-validation fallback is the backward-compat
        safety net for callers who constructed ``LLMClient()``
        (no args, relying on env vars). The
        recommended path is ``ClientConfig.from_env()``; the
        fallback exists so old code doesn't silently break on
        ``ping()`` / ``list_models()`` calls.
        """
        os.environ["LLMKIT_PROVIDER"] = "openai"
        os.environ["LLMKIT_MODEL"] = "gpt-5"
        try:
            # _skip_validation=True + no explicit config: cfg.default_*
            # starts at None, the post-validation fallback
            # resolves from env vars, matching the no-args
            # ``LLMClient()`` path.
            client = LLMClient(
                config=ClientConfig(
                    default_provider=None,
                    default_model=None,
                ),
            )
            assert client._default_provider == "openai"
            assert client._default_model == "gpt-5"
        finally:
            del os.environ["LLMKIT_PROVIDER"]
            del os.environ["LLMKIT_MODEL"]

        # An explicit config value is NEVER overridden by the
        # post-validation fallback (the fallback only fires when
        # the field is still None): a bare ``or`` would have made
        # env win over an explicit config value.
        os.environ["LLMKIT_PROVIDER"] = "openai"
        try:
            cfg = ClientConfig(default_provider="mock")
            client = LLMClient(cfg)
            assert client._default_provider == "mock"
        finally:
            del os.environ["LLMKIT_PROVIDER"]

        # The recommended path remains ClientConfig.from_env().
        os.environ["LLMKIT_PROVIDER"] = "openai"
        os.environ["LLMKIT_MODEL"] = "gpt-5"
        try:
            cfg = ClientConfig.from_env()
            client = LLMClient(cfg)
            assert client._default_provider == "openai"
            assert client._default_model == "gpt-5"
        finally:
            del os.environ["LLMKIT_PROVIDER"]
            del os.environ["LLMKIT_MODEL"]


class TestFailClosedEmbed:
    """Embed model resolution (no fail-closed for embed; it can be
    None and is only needed for embed() calls)."""

    def test_embed_model_can_be_none(self):
        client = LLMClient(
            default_provider="mock",
            default_model="mock/helmsman",
        )
        # No embed model set; that's fine (embed() will use its own
        # default or raise when called without a model).
        assert client._default_embed_model is None


class TestResolveConfigErrorType:
    """_resolve raises LLMKitConfigurationError, not ValueError: a plain
    ValueError leaks implementation detail and forces callers to
    special-case it.
    """

    def test_missing_default_model_raises_config_error(self, monkeypatch):
        from llmkit.messages import Message, Role

        # The autouse _mock_env fixture sets LLMKIT_MODEL=mock/helmsman, which
        # the post-validation fallback would use to fill _default_model
        # before _resolve runs. delenv it so the missing-model path is reached.
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        # default_model=None so construction doesn't fail
        # closed before we reach _resolve.
        client = LLMClient(
            default_provider="mock",
            default_model=None,
        )
        client._default_model = None
        with pytest.raises(LLMKitConfigurationError, match="No model specified"):
            client.complete([Message(Role.USER, "hi")])

    def test_missing_embed_model_raises_config_error(self, monkeypatch):
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        client = LLMClient(
            default_provider="mock",
            default_model="mock/helmsman",
            default_embed_model=None,
        )
        client._default_embed_model = None
        with pytest.raises(LLMKitConfigurationError, match="No model specified"):
            client.embed(["hello"])


class TestCLIFailClosed:
    """The CLI passes mock explicitly (a conscious CLI choice, not a
    library default)."""

    def test_cli_build_client_passes_mock(self, monkeypatch):
        from llmkit import cli_client

        # Capture what _build_client passes to LLMClient.
        captured = {}

        def fake_llm_client(**kwargs):
            captured.update(kwargs)
            return LLMClient(**kwargs)

        monkeypatch.setattr(cli_client, "LLMClient", fake_llm_client)

        from llmkit.cli_options import ProviderOptions

        cli_client._build_client(ProviderOptions())

        assert captured["default_provider"] == "mock"
        # The typed no-model law owns the model-less face (the
        # constructor's env fallback reads LLMKIT_MODEL / LLMKIT_EMBED_MODEL).
        assert captured["default_model"] is None
        assert captured["default_embed_model"] is None
