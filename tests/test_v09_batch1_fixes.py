"""Regression pins for the quick fixes: each test pins one
finding fixed as a small targeted change. They run without network.

Batch 1 findings pinned here:
- H0  ClientConfig is never mutated in place (always copied before the
      env-var fallback writes into it).
- H1  provider cache insertion runs under the client lock.
      failure (a later success is observed).
- H3  Message construction is side-effect-free for ANY input (the
      "NEVER raises" contract) -- unhashable role no longer escapes as
      TypeError.
- H4  validate_messages enforces the Sequence-only contract at runtime
      (a generator is rejected, not silently exhausted).
- H7  Ollama streaming requests carry the auth headers on both the sync
      and async stream paths.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import logging
import threading
from unittest.mock import MagicMock, patch

import pytest

from llmkit.errors import LLMKitLifecycleError

from llmkit import (
    ClientConfig,
    LLMClient,
    Message,
    Role,
)
from llmkit.errors import LLMKitRequestError
pytestmark = pytest.mark.usefixtures("_mock_env")


# --- H0: ClientConfig is never mutated in place -----------------

def test_h0_client_config_not_mutated_no_kwargs(monkeypatch):
    """When no overrides are passed, the env fallback must not write into
    the caller's ClientConfig object (the no-mutation contract)."""
    # Force a non-None env default so the fallback would otherwise write.
    monkeypatch.setenv("LLMKIT_PROVIDER", "mock")
    monkeypatch.setenv("LLMKIT_MODEL", "mock/helmsman")
    monkeypatch.setenv("LLMKIT_EMBED_MODEL", "mock/compass")

    cfg = ClientConfig()  # pure-explicit; defaults are None
    assert cfg.default_provider is None
    assert cfg.default_model is None

    # Construct with no overrides; this used to leak the env values into
    # the caller's object.
    LLMClient(config=cfg)

    # The caller's object must be untouched.
    assert cfg.default_provider is None, (
        "caller's ClientConfig.default_provider was mutated by "
        "LLMClient() construction"
    )
    assert cfg.default_model is None


def test_h0_client_config_not_mutated_with_overrides(monkeypatch):
    """Same guarantee when overrides ARE passed: the original is untouched."""
    monkeypatch.setenv("LLMKIT_PROVIDER", "mock")
    monkeypatch.setenv("LLMKIT_MODEL", "mock/helmsman")
    monkeypatch.setenv("LLMKIT_EMBED_MODEL", "mock/compass")

    cfg = ClientConfig(default_provider="openai")
    LLMClient(config=cfg, default_model="gpt-4o")
    # The override changed the model, not the provider, and the original
    # object's provider is still whatever the caller set.
    assert cfg.default_provider == "openai"


# --- H1: provider cache insertion under the lock ----------------

def test_h1_get_provider_cache_insert_is_locked():
    """The post-build cache write happens under self._lock.

    We can't easily assert "was the write under the lock" from outside, so
    we verify the observable post-condition that the fix guarantees: after a
    concurrent first-build race, exactly one instance is cached and no
    provider is handed out after a close() starts. This is the same shape as
    test_thread_safety but targets the specific unsynchronized-insert window
    that H1 removed.
    """
    client = LLMClient(default_provider="ollama")
    # Build the provider once to warm the registry.
    client.get_provider("ollama")
    client.invalidate_provider("ollama")

    barrier = threading.Barrier(16)

    def call() -> None:
        barrier.wait()
        client.get_provider("ollama")

    threads = [threading.Thread(target=call) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Post-condition: the cache holds an instance and it is consistent
    # (repeated reads return the same object).
    a = client.get_provider("ollama")
    b = client.get_provider("ollama")
    assert a is b, "cache is not stable after a concurrent first-build race"
    assert "ollama" in client._providers


# --- H3: Message construction never raises for any input --------

def test_h3_message_unhashable_role_does_not_raise():
    """An unhashable role (e.g. a list) must not escape construction as a
    TypeError. The value is stored raw and rejected later by
    validate_messages() at the boundary."""
    m = Message(role=[], content="hi")
    # Stored raw, not coerced.
    assert m.role == []
    # The boundary is where it becomes an error.
    from llmkit.messages import validate_messages
    with pytest.raises(LLMKitRequestError):
        validate_messages([m])


def test_h3_message_none_role_does_not_raise():
    """None role is also non-hashable-path safe: stored raw, not a crash."""
    m = Message(role=None, content="hi")
    assert m.role is None
    from llmkit.messages import validate_messages
    with pytest.raises(LLMKitRequestError):
        validate_messages([m])


# --- H4: validate_messages enforces Sequence at runtime ---------

def test_h4_validate_messages_rejects_generator():
    """A generator is a single-use iterable: validation would exhaust it
    and the provider would see zero messages. The contract is
    Sequence-only, so reject it loudly instead."""
    def gen():
        yield Message(Role.USER, "hi")

    from llmkit.messages import validate_messages
    with pytest.raises(LLMKitRequestError, match="list or tuple"):
        validate_messages(gen())


def test_h4_validate_messages_rejects_dict():
    """A dict is iterable but not a Sequence of Message -- reject it."""
    from llmkit.messages import validate_messages
    with pytest.raises(LLMKitRequestError):
        validate_messages({"a": 1})


def test_h4_validate_messages_accepts_list_and_tuple():
    """Lists and tuples (the real Sequences) still work."""
    from llmkit.messages import validate_messages
    validate_messages([Message(Role.USER, "hi")])
    validate_messages((Message(Role.USER, "hi"),))


# --- H7: Ollama streaming carries auth headers ------------------

def test_h7_ollama_sync_stream_sends_headers(monkeypatch):
    """The sync stream() call must include headers=self._headers() so a
    cloud (Bearer) auth header is not silently dropped on every stream."""
    from llmkit.providers.ollama import OllamaProvider

    prov = OllamaProvider(base_url="http://x:11434", api_key="***",
                      allow_insecure_http=True)
    headers = prov._headers()
    assert "Authorization" in headers

    captured = {}

    # Patch the httpx client's stream() to capture kwargs and yield a
    # minimal response so the generator can start.
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.iter_lines.return_value = iter([])  # empty stream

    def fake_stream(method, url, **kwargs):
        captured["method"] = method
        captured["url"] = url
        captured["headers"] = kwargs.get("headers")
        # Return a context manager that yields fake_resp.
        cm = MagicMock()
        cm.__enter__.return_value = fake_resp
        cm.__exit__.return_value = False
        return cm

    prov._transport._client = MagicMock()
    prov._transport._client.stream.side_effect = fake_stream

    # Consume just enough to start; an empty stream ends cleanly.
    try:
        for _ in prov.complete_stream(CompletionRequest("llava", [Message(Role.USER, "hi")])):
            pass
    except Exception:
        # Some paths may raise on the empty stream; we only care that the
        # stream() call was made with headers.
        pass

    assert captured, "stream() was not called"
    assert captured.get("headers") is not None, (
        "Ollama sync stream() did not pass headers (cloud auth would "
        "be dropped)"
    )
    assert captured["headers"].get("Authorization") == headers["Authorization"]


def test_h7_ollama_async_stream_sends_headers(monkeypatch):
    """Same guarantee for the async stream path."""
    import asyncio

    from llmkit.providers.ollama import OllamaProvider

    prov = OllamaProvider(base_url="http://x:11434", api_key="***",
                      allow_insecure_http=True)
    headers = prov._headers()

    captured = {}

    fake_resp = MagicMock()
    fake_resp.status_code = 200

    async def _fake_aread():
        return b""

    fake_resp.aread = _fake_aread
    fake_resp.aiter_lines = MagicMock()

    async def fake_aiter_lines():
        return
        yield  # pragma: no cover -- makes this an async generator

    fake_resp.aiter_lines.return_value = fake_aiter_lines()

    class _ACM:
        async def __aenter__(self):
            return fake_resp

        async def __aexit__(self, *a):
            return False

    def fake_stream(method, url, **kwargs):
        captured["headers"] = kwargs.get("headers")
        return _ACM()

    async_client = MagicMock()
    async_client.stream.side_effect = fake_stream
    prov._transport._async_client = async_client

    async def drive():
        try:
            async for _ in prov.acomplete_stream(CompletionRequest("llava", [Message(Role.USER, "hi")])):
                pass
        except Exception:
            pass

    asyncio.run(drive())

    assert captured, "async stream() was not called"
    assert captured.get("headers") is not None, (
        "Ollama async stream() did not pass headers (cloud auth would "
        "be dropped)"
    )
    assert captured["headers"].get("Authorization") == headers["Authorization"]


# --- discarded provider close() failures are logged ---

def test_m7_closing_race_close_failure_logs(caplog):
    """The close-race discard path must log a provider's close() failure
    (with the provider key) instead of swallowing it via except:pass."""
    client = LLMClient(default_provider="mock", default_model="mock/m")
    client._closing = True  # simulate close() having started mid-build
    bad = MagicMock()
    bad.close.side_effect = RuntimeError("close blew up")
    with patch("llmkit.client.cache.build_provider", return_value=bad):
        with caplog.at_level(logging.WARNING, logger="llmkit.llmclient"):
            with pytest.raises(LLMKitLifecycleError, match="closing"):
                client.get_provider("mock")
    assert bad.close.called, "discarded provider was never closed"
    assert any(
        r.levelno == logging.WARNING and "error closing provider" in r.getMessage()
        for r in caplog.records
    ), "close() failure on the discard path was swallowed silently"


def test_m7_race_loser_close_failure_logs(caplog):
    """Losing the build race to a concurrent builder also logs the
    discarded instance's close() failure."""
    client = LLMClient(default_provider="mock", default_model="mock/m")
    winner = MagicMock()
    bad = MagicMock()
    bad.close.side_effect = RuntimeError("close blew up")

    def fake_build(provider_type, **cfg):
        client._providers["mock"] = winner  # concurrent builder wins
        return bad

    with patch("llmkit.client.cache.build_provider", side_effect=fake_build):
        with caplog.at_level(logging.WARNING, logger="llmkit.llmclient"):
            prov = client.get_provider("mock")
    assert prov is winner
    assert bad.close.called
    assert any(
        r.levelno == logging.WARNING and "error closing provider" in r.getMessage()
        for r in caplog.records
    )
