"""Batch 2 (client lifecycle + config honesty) -- pins.

Every lead was verified against the tree before pinning. Six of seven are
real and fixed; M8 was DISMISSED
against a test-pinned design:

- H1: AsyncLLMClient.invalidate_provider() sync-closed a provider holding
  a live httpx.AsyncClient instead of deferring it to _displaced_async for
  aclose() (swap_provider had the branch; invalidate did not).
- M12: AsyncLLMClient.close() released only _providers; displaced providers
  (async side already released) leaked their SYNC resources and the list
  was never cleared.
- M9: invalidate_provider()/swap_provider() never dropped the client's
  resolved-model-metadata cache for the affected provider, so a rebuilt
  provider served the old one's resolved rows.
- M4: model_data_dir path checks resolved RELATIVE consumer paths against
  the process CWD, rejecting valid relative paths unless the process
  happened to run from inside the dir.
- M7: an explicitly-passed empty provider config {} was silently treated
  as "no config" (defaults), bypassing the documented fail-closed 'type'
  field requirement. One lifecycle test used {} as close-race scaffolding;
  it now names the type explicitly -- scaffolding, not a contract change.
- H2: the provider ABC's four canonical completion signatures omitted the
  structured_output kwarg the client engine sends (only ollama, the one
  provider with structured_output_override, accepted it). The ABC plus
  every shipped provider signature now declares it.
- M8: DISMISSED -- the post-validation env fallback's falsy fill is a
  documented AND test-pinned design (test_client_config_env.py,
  TestM0ConfigFirstPrecedence.test_client_resolves_empty_config_to_env: an
  explicitly-passed empty string is "no value" and resolves to the env
  default). The constructor's "passed (even None) overrides" promise
  describes the config-merge layer; the env layer has its own documented
  rule. The review read the two layers as one. No fix; the guard below
  pins the omitted-fields fill.
"""

from __future__ import annotations

import asyncio
import inspect
import shutil
from pathlib import Path

import pytest

import llmkit
from llmkit import AsyncLLMClient, ClientConfig, LLMClient
from llmkit.errors import LLMKitConfigurationError
from llmkit.provider import LLMProvider


class _LiveAsync:
    """httpx.AsyncClient stand-in: live until aclose() marks it closed."""

    is_closed = False


class _AsyncHolder:
    """Provider-shaped test double holding a live async client (the
    predicate consumes the held_async_resources contract)."""

    def __init__(self, key: str = "k") -> None:
        self.provider_key = key
        self._async_client = _LiveAsync()
        self.sync_closed = False
        self.aclosed = False

    def held_async_resources(self):
        # The contract the predicate consumes.
        return [self._async_client]

    def close(self) -> None:
        self.sync_closed = True

    async def aclose(self) -> None:
        self.aclosed = True
        self._async_client.is_closed = True


# --- H1: invalidate_provider defers live-async holders on async clients ---

def test_invalidate_defers_live_async_on_async_client() -> None:
    async def scenario() -> None:
        c = AsyncLLMClient()
        fake = _AsyncHolder("k")
        c.swap_provider("k", fake)
        c.invalidate_provider("k")
        # The live async holder must NOT be sync-closed; aclose() owns it.
        assert not fake.sync_closed
        assert fake in c._displaced_async
        await c.aclose()
        assert fake.sync_closed and fake.aclosed
        assert c._displaced_async == []

    asyncio.run(scenario())


# --- M12: close() releases the displaced providers' sync side -----------

def test_async_close_drains_displaced_sync_side() -> None:
    async def scenario() -> None:
        c = AsyncLLMClient()
        a = _AsyncHolder("k")
        c.swap_provider("k", a)
        b = _AsyncHolder("k")
        b._async_client.is_closed = True  # sync-only; close() may proceed
        c.swap_provider("k", b)           # a displaced (live async side)
        await a.aclose()                  # release a's async side first
        c.close()                         # sync teardown must reach a too
        assert a.sync_closed, "displaced provider's sync side leaked"
        assert b.sync_closed
        assert c._displaced_async == []

    asyncio.run(scenario())


# --- M9: provider replacement drops stale resolved metadata --------------

def test_invalidate_and_swap_drop_resolved_model_info() -> None:
    c = LLMClient()
    c._resolved_model_info[("k", "m")] = object()
    c._resolved_model_info[("other", "x")] = object()
    c.invalidate_provider("k")
    assert ("k", "m") not in c._resolved_model_info
    assert ("other", "x") in c._resolved_model_info  # others untouched
    c._resolved_model_info[("k", "m2")] = object()
    c.swap_provider("k", _AsyncHolder("k"))
    assert ("k", "m2") not in c._resolved_model_info


# --- M7: an explicit {} is a present config and needs 'type' ------------

def test_empty_provider_config_requires_type() -> None:
    c = LLMClient(provider_configs={"mock": {}})
    with pytest.raises(LLMKitConfigurationError, match="type"):
        c.get_provider("mock")


# --- M8 (dismissed): env fills omitted fields per the M0 design ----------

def test_env_fills_omitted_fields(monkeypatch) -> None:
    """The M0 precedence design: omitted fields fall to env defaults."""
    monkeypatch.setenv("LLMKIT_PROVIDER", "ollama")
    monkeypatch.setenv("LLMKIT_MODEL", "ollama/llava")
    c = LLMClient()
    assert c._default_provider == "ollama"
    assert c._default_model == "ollama/llava"


# --- M4: model_data_dir joins relative paths to the root -----------------

def _consumer_copy(dest: Path) -> Path:
    """A valid consumer model-data file: a copy of the bundled openai table."""
    src = Path(llmkit.__file__).parent / "data" / "openai_models.json"
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "openai_models.json"
    shutil.copy(src, out)
    return out


def test_model_data_dir_joins_relative_paths(tmp_path, monkeypatch) -> None:
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")  # hostile CWD
    root = tmp_path / "data"
    f = _consumer_copy(root / "sub")
    assert f.is_file()
    cfg = ClientConfig(
        default_provider="mock",
        default_model="mock/test",
        model_data_dir=str(root),
        model_data_files={"openai": ["sub/openai_models.json"]},
    )
    client = LLMClient(config=cfg)  # the relative path joins the root
    assert "openai" in client._consumer_data


def test_model_data_dir_escape_still_refused(tmp_path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "outside.json"
    src = Path(llmkit.__file__).parent / "data" / "openai_models.json"
    shutil.copy(src, outside)
    cfg = ClientConfig(
        default_provider="mock",
        default_model="mock/test",
        model_data_dir=str(root),
        model_data_files={"openai": ["../outside.json"]},
    )
    with pytest.raises(LLMKitConfigurationError):
        LLMClient(config=cfg)


# --- H2: the ABC completion contract carries structured_output ------------

def test_abc_completion_signatures_declare_structured_output() -> None:
    for name in ("complete", "complete_stream", "acomplete", "acomplete_stream"):
        params = inspect.signature(getattr(LLMProvider, name)).parameters
        assert "request" in params, name
    import dataclasses
    from llmkit.request import CompletionRequest
    assert "structured_output" in {f.name for f in dataclasses.fields(CompletionRequest)}


def test_ollama_the_override_provider_accepts_the_kwarg() -> None:
    from llmkit.providers.ollama.provider import OllamaProvider

    assert "request" in inspect.signature(
        OllamaProvider.complete).parameters