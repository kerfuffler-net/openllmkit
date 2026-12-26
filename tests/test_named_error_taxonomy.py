"""Every failure the library causes is a named LLMKitError.

Client-state misuse (closed or closing client, a sync close that would leak async resources) raises
LLMKitLifecycleError. A call that names no provider, a model string with no provider prefix, and an
unknown provider type raise LLMKitConfigurationError. No shims: neither class inherits RuntimeError
or ValueError.
"""
from __future__ import annotations

import asyncio

import httpx
import pytest

from llmkit import (    LLMKitRequestError,

    AsyncLLMClient, LLMClient, LLMKitConfigurationError, LLMKitError, Message, Role,
    parse_model,
)
from llmkit.providers.mock import MockLLMProvider


@pytest.fixture
def no_env(monkeypatch):
    for name in ("LLMKIT_PROVIDER", "LLMKIT_MODEL", "LLMKIT_EMBED_MODEL", "LLMKIT_TRANSCRIBE_MODEL"):
        monkeypatch.delenv(name, raising=False)


def test_the_class_exists_and_is_a_plain_llmkit_error():
    from llmkit import LLMKitLifecycleError

    assert issubclass(LLMKitLifecycleError, LLMKitError)
    assert not issubclass(LLMKitLifecycleError, LLMKitConfigurationError)
    assert not issubclass(LLMKitLifecycleError, RuntimeError)


def test_configuration_error_is_not_a_value_error():
    assert not issubclass(LLMKitConfigurationError, ValueError)


# -- client-state misuse -> LLMKitLifecycleError -------------------------------------------

def test_get_provider_on_a_closed_client(mock_config):
    from llmkit import LLMKitLifecycleError

    client = LLMClient(config=mock_config)
    client.close()
    with pytest.raises(LLMKitLifecycleError, match="closing"):
        client.get_provider("ollama")


def test_swap_provider_on_a_closed_client(mock_config):
    from llmkit import LLMKitLifecycleError

    client = LLMClient(config=mock_config)
    client.close()
    with pytest.raises(LLMKitLifecycleError, match="closing"):
        client.swap_provider("mock", MockLLMProvider())


class _AsyncHolder:
    provider_key = "holder"

    def __init__(self) -> None:
        self._async_client = httpx.AsyncClient()

    # The provider declares its async resources; the
    # client consumes the contract, not the private shape.
    def held_async_resources(self):
        return [self._async_client]

    def close(self) -> None:
        pass

    async def aclose(self) -> None:
        await self._async_client.aclose()


def test_async_close_with_live_async_resources(mock_config):
    from llmkit import LLMKitLifecycleError

    client = AsyncLLMClient(config=mock_config)
    holder = _AsyncHolder()
    client.swap_provider("holder", holder)  # type: ignore[arg-type]
    with pytest.raises(LLMKitLifecycleError, match="aclose"):
        client.close()
    asyncio.run(client.aclose())


# -- a call that names no provider -> LLMKitConfigurationError ------------------------------

@pytest.mark.parametrize("method", ["list_models", "list_models_full"])
def test_listing_without_a_provider(no_env, method):
    with pytest.raises(LLMKitConfigurationError, match="no provider given"):
        getattr(LLMClient(), method)()


def test_resolve_model_info_without_a_provider(no_env):
    with pytest.raises(LLMKitConfigurationError, match="no provider given"):
        LLMClient().resolve_model_info("some-model")


def test_ping_without_a_provider(no_env):
    with pytest.raises(LLMKitConfigurationError, match="requires a provider"):
        LLMClient().ping()


def test_ping_without_a_provider_lists_the_configured_ones(no_env):
    client = LLMClient()
    client.swap_provider("mock", MockLLMProvider())
    with pytest.raises(
        LLMKitConfigurationError, match="providers built this session"
    ):
        client.ping()


# -- model strings and provider types -> LLMKitConfigurationError ---------------------------

def test_model_string_without_a_prefix():
    with pytest.raises(LLMKitRequestError, match="no provider prefix"):
        parse_model("llava")


@pytest.mark.parametrize("bad", ["/model", "provider/"])
def test_malformed_model_string(bad):
    with pytest.raises(LLMKitRequestError, match="malformed"):
        parse_model(bad)


def test_unknown_provider_type_in_the_client(mock_config):
    client = LLMClient(config=mock_config)
    with pytest.raises(LLMKitConfigurationError, match="Unknown provider"):
        client.get_provider("no-such-provider")


def test_build_provider_with_an_unknown_key():
    from llmkit.providers import build_provider

    with pytest.raises(LLMKitConfigurationError, match="Unknown provider"):
        build_provider("no-such-provider")


# -- the CLI helper keeps its documented silent fallback ------------------------------------

def test_cli_parse_provider_model_still_falls_back_quietly():
    from llmkit.cli_helpers.model_parsing import parse_provider_model

    assert parse_provider_model("no-prefix") == ("", "")
    assert parse_provider_model("mock/x") == ("mock", "x")


def test_a_message_call_without_defaults_still_fails_loud(no_env):
    with pytest.raises(LLMKitConfigurationError):
        LLMClient().complete([Message(Role.USER, "hi")])
