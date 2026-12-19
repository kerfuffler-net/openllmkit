"""The client mixin is split by I/O honesty.

ClientMixin = no-I/O core; SyncIOMixin = blocking spellings + threading-lock usage; AsyncIOMixin = worker-thread twins + asyncio-lock usage. The blocking spellings are off the async client's surface entirely (a clean break).
"""
import asyncio
import inspect

import pytest

from llmkit.client import AsyncLLMClient, LLMClient
from llmkit.client.base import AsyncIOMixin, ClientMixin, SyncIOMixin

BLOCKING = ("list_models", "list_models_full", "ping", "resolve_model_info")


def test_class_hierarchy():
    assert issubclass(LLMClient, SyncIOMixin) and issubclass(SyncIOMixin, ClientMixin)
    assert issubclass(AsyncLLMClient, AsyncIOMixin) and issubclass(AsyncIOMixin, ClientMixin)
    assert not issubclass(AsyncLLMClient, SyncIOMixin)
    assert not issubclass(LLMClient, AsyncIOMixin)


@pytest.mark.parametrize("name", BLOCKING)
def test_blocking_spellings_leave_the_async_surface(name):
    assert not hasattr(AsyncLLMClient, name)
    assert not hasattr(ClientMixin, name)
    assert hasattr(LLMClient, name)


@pytest.mark.parametrize("name", BLOCKING)
def test_async_twins_exist_only_on_async(name):
    assert inspect.iscoroutinefunction(getattr(AsyncLLMClient, "a" + name))
    assert not hasattr(LLMClient, "a" + name)


def test_usage_methods_live_on_the_right_mixin():
    assert not hasattr(ClientMixin, "record_usage")
    assert not hasattr(ClientMixin, "reset_usage")
    assert not inspect.iscoroutinefunction(LLMClient.record_usage)
    assert inspect.iscoroutinefunction(AsyncLLMClient.record_usage)
    assert inspect.iscoroutinefunction(AsyncLLMClient.reset_usage)


def test_async_client_still_records_usage():
    c = AsyncLLMClient(default_provider="ollama")
    asyncio.run(c.record_usage("m", {"input_tokens": 3, "output_tokens": 2}))
    assert c.usage.input_tokens == 3
    asyncio.run(c.reset_usage())
    assert c.usage.input_tokens == 0
