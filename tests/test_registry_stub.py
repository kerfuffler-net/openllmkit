"""Tests for the provider registry and StubProvider.

Covers the broken-install contract (module exists, import
fails -> stub + WARNING, remaining providers continue) and the
stub construction faces (the key-before-super order, the reason
reporting).
"""

from __future__ import annotations

from llmkit.capabilities import capabilities_of
from llmkit.errors import LLMKitError, LLMKitUnavailableError

from contextlib import contextmanager
from unittest.mock import patch

import pytest

from llmkit.providers import (
    PROVIDER_REGISTRY,
    _make_stub_class,
    _populate_registry,
    list_providers,
)
from llmkit.providers.stub import StubProvider


class TestStubProvider:
    def test_instantiation_does_not_crash(self):
        # Mechanics: provider_key assigns BEFORE super().__init__() --
        # the base constructor requires a non-empty key.
        stub = StubProvider(key="broken", reason="import failed: boom")
        assert stub.provider_key == "broken"
        assert stub._reason == "import failed: boom"

    def test_stub_has_base_infrastructure(self):
        stub = StubProvider(key="broken", reason="x")
        # The base class does not create the httpx.Client
        # eagerly -- subclasses call _init_client() after their own
        # validation. The stub has no real transport (it raises on every
        # call), so it never calls _init_client() and the transport's
        # sync client stays None. The lock and logger are still allocated
        # eagerly.
        assert stub._transport._client is None
        assert stub._lock is not None
        assert stub._log is not None

    def test_default_stub_instantiable(self):
        # No-arg construction must not raise (used by _BoundStub()).
        stub = _make_stub_class("fake", reason="module fake not found")
        inst = stub()
        assert inst.provider_key == "fake"
        assert inst._reason == "module fake not found"

    @pytest.mark.parametrize("method", [
        "complete", "embed", "list_models",
        "list_models_full",
    ])
    def test_sync_methods_raise_not_implemented(self, method):
        stub = StubProvider(key="broken", reason="r")
        with pytest.raises(NotImplementedError, match="broken"):
            getattr(stub, method)()

    def test_complete_stream_raises_on_iteration(self):
        # Generator law (base ABC): the raise surfaces on first
        # iteration, never at the call.
        stub = StubProvider(key="broken", reason="r")
        gen = stub.complete_stream()
        with pytest.raises(NotImplementedError, match="broken"):
            next(gen)

    def test_stub_unavailable_error_two_parent_contract(self):
        # The documented two-parent contract: LLMKitUnavailableError
        # subclasses BOTH LLMKitError (catch-the-base) and
        # NotImplementedError (the "not implemented yet" pin face).
        stub = StubProvider(key="broken", reason="r")
        with pytest.raises(LLMKitUnavailableError) as exc_info:
            stub.complete()
        assert isinstance(exc_info.value, LLMKitError)
        assert isinstance(exc_info.value, NotImplementedError)


class TestRegistryPopulation:
    # Each population test clears the registry immediately before calling
    # _populate_registry() so it starts from a known-empty state (the
    # registry populates lazily and _populate_registry early-returns if it
    # is non-empty). Teardown restores the pre-test registry contents: the
    # registry is process-global state shared by the whole suite, and a
    # cleared (or synthetically populated) registry would break later
    # tests that resolve real providers lazily -- e.g.
    # test_thread_safety / test_slash_commands get
    # "Unknown provider type 'ollama'" when the registry is stuck at the
    # synthetic entries left behind by an earlier run. Restoring the
    # snapshot also guarantees the patched synthetic entries (missing-module
    # stubs, fake classes) never leak into the next test's view.
    @contextmanager
    def _populate_fresh(self, patched_map: dict, *, find_spec_value):
        saved = dict(PROVIDER_REGISTRY)
        try:
            with patch.dict("llmkit.providers._REGISTRY_IMPORTS", patched_map, clear=True), \
                 patch("importlib.util.find_spec", return_value=find_spec_value):
                PROVIDER_REGISTRY.clear()
                _populate_registry()
                yield
        finally:
            PROVIDER_REGISTRY.clear()
            PROVIDER_REGISTRY.update(saved)

    def test_missing_module_gets_stub(self):
        with self._populate_fresh(
                {"ghost": ("llmkit.providers.ghost", "GhostProvider")},
                find_spec_value=None):
            assert "ghost" in PROVIDER_REGISTRY
            cls = PROVIDER_REGISTRY["ghost"]
            assert capabilities_of(cls).stub is True
            inst = cls()
            with pytest.raises(NotImplementedError):
                inst.complete()

    def test_missing_class_gets_stub(self):
        import sys
        broken_mod = type(sys)("llmkit.providers.broken")
        with patch.dict(sys.modules, {"llmkit.providers.broken": broken_mod}), \
             self._populate_fresh(
                {"broken": ("llmkit.providers.broken", "BrokenProvider")},
                find_spec_value=object()):
            # Module imports fine but the class is missing -> getattr
            # raises AttributeError, caught by the widened catch -> stub.
            assert "broken" in PROVIDER_REGISTRY
            assert capabilities_of(PROVIDER_REGISTRY["broken"]).stub is True

    def test_broken_entry_does_not_block_later_healthy_entry(self):
        # The except branch in _populate_registry does not propagate, so a
        # broken entry earlier in the map does not prevent a later healthy
        # entry from registering as its real class.
        import sys
        broken_mod = type(sys)("llmkit.providers.broken")
        with patch.dict(sys.modules, {"llmkit.providers.broken": broken_mod}), \
             self._populate_fresh(
                {"broken": ("llmkit.providers.broken", "BrokenProvider"),
                 "mock": ("llmkit.providers.mock", "MockLLMProvider")},
                find_spec_value=object()):
            assert capabilities_of(PROVIDER_REGISTRY["broken"]).stub is True
            mock_cls = PROVIDER_REGISTRY["mock"]
            assert capabilities_of(mock_cls).stub is False
            from llmkit.providers.mock import MockLLMProvider
            assert mock_cls is MockLLMProvider


class TestListProviders:
    def test_stub_reason_reported_not_none(self):
        # list_providers reads the reason off the CLASS slot (it never
        # instantiates), so the pre-bound class fact is what a
        # registry reader sees.
        entry_cls = _make_stub_class("fake", reason="import failed: boom")
        entries = {e["key"]: e for e in _snapshot_with(entry_cls, "fake")}
        assert entries["fake"]["is_stub"] is True
        assert entries["fake"]["reason"] == "import failed: boom"


def _snapshot_with(cls, key):
    """Build a list_providers() view with a known stub class injected."""
    saved = dict(PROVIDER_REGISTRY)
    try:
        PROVIDER_REGISTRY[key] = cls
        return list_providers()
    finally:
        PROVIDER_REGISTRY.clear()
        PROVIDER_REGISTRY.update(saved)


def test_two_direct_stubs_keep_their_own_reason():
    # Direct construction writes instance shadows only: the class
    # slot is the registry's pre-bound fact, never a constructor's.
    a = StubProvider(key="alpha", reason="alpha reason")
    b = StubProvider(key="beta", reason="beta reason")
    assert a._reason == "alpha reason"
    assert b._reason == "beta reason"
    # No constructor touched the class slot (the registry law).
    assert StubProvider._reason == ""
