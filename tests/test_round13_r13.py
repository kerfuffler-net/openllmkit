"""Pins for the round-13 wave concurrency contract: the model-information
loader's fast path must read the era pointer exactly once -- a concurrent
``reload`` clears the pointer under the lock, and a fast path that re-reads
the pointer on the return statement hands callers ``None`` (which the
call sites crash on) -- with the docstring naming the actual
mechanics, never a thread-safety claim the code does not make."""

import io

import pytest

import llmkit.density as di
import llmkit.model_info as mi
from llmkit.errors import LLMKitConfigurationError
from llmkit.provider import LLMProvider


class _TornCacheLookup(mi.ModelInfoLookup):
    """Simulates the torn window: the pointer reads truthy once, then None."""

    @property
    def _loaded(self):
        self._reads = getattr(self, "_reads", 0) + 1
        if self._reads == 1:
            return mi._Loaded()  # the non-None check must see the published era
        return None  # a concurrent reload cleared it before the re-read


class TestEnsureLoadedSingleRead:
    def test_fast_path_returns_the_cache_it_checked(self):
        lookup = _TornCacheLookup.__new__(_TornCacheLookup)
        result = lookup._ensure_loaded()
        # The returned era is the value the non-None check saw. Under
        # the torn double-read face the return statement re-read the
        # pointer, got the reload's clear, and handed the caller None.
        assert result.cache == {}
        assert lookup._reads == 1

    def test_docstring_names_the_single_read_not_a_false_claim(self):
        doc = mi.ModelInfoLookup._ensure_loaded.__doc__
        assert "ONCE" in doc
        assert "reload" in doc
        assert "Thread-safe via" not in doc


class _FakeRef:
    """A resources.files(...) stand-in serving the failure of the day."""

    def __init__(self, behavior):
        self._behavior = behavior

    def open(self, *args, **kwargs):
        return self._behavior()


class _FakeResources:
    def __init__(self, behavior):
        self._behavior = behavior

    def files(self, package):
        import types

        holder = types.SimpleNamespace()
        holder.joinpath = lambda name: _FakeRef(self._behavior)
        return holder


class TestDensityLoaderTypedErrors:
    def test_missing_calibration_refuses_typed(self, monkeypatch):
        # An absent calibration is a broken install: typed, not OSError.
        monkeypatch.setattr(di, "_FAMILIES", None)
        monkeypatch.setattr(
            di, "resources", _FakeResources(lambda: (_ for _ in ()).throw(
                FileNotFoundError("gone")))
        )
        with pytest.raises(LLMKitConfigurationError, match="broken install"):
            di._load_families()

    def test_malformed_json_refuses_typed(self, monkeypatch):
        # A data file that does not parse is typed, not JSONDecodeError.
        monkeypatch.setattr(di, "_FAMILIES", None)
        monkeypatch.setattr(
            di,
            "resources",
            _FakeResources(lambda: io.StringIO('{"broken": ')),
        )
        with pytest.raises(LLMKitConfigurationError, match="failed to load"):
            di._load_families()

    def test_validation_failure_refuses_typed_with_message(self, monkeypatch):
        # A parseable-but-invalid calibration is typed AND carries the
        # original validation message.
        monkeypatch.setattr(di, "_FAMILIES", None)
        monkeypatch.setattr(
            di, "resources", _FakeResources(lambda: io.StringIO("{}"))
        )
        with pytest.raises(LLMKitConfigurationError, match="failed validation"):
            di._load_families()

    def test_non_object_json_root_refuses_typed(self, monkeypatch):
        # A valid-JSON non-object root refuses typed before the schema
        # reads instead of dying on .get() as a bare AttributeError.
        monkeypatch.setattr(di, "_FAMILIES", None)
        monkeypatch.setattr(
            di, "resources", _FakeResources(lambda: io.StringIO("[]"))
        )
        with pytest.raises(LLMKitConfigurationError, match="top-level JSON"):
            di._load_families()


class TestReloadFamiliesDoor:
    def test_reload_swaps_after_success(self, monkeypatch):
        monkeypatch.setattr(di, "_FAMILIES", {"old": 1})
        monkeypatch.setattr(
            di, "_read_and_validate_families", lambda: {"fresh": True}
        )
        di.reload_families()
        assert di._FAMILIES == {"fresh": True}

    def test_failed_reload_keeps_old_calibration(self, monkeypatch):
        # Validate-before-swap: a broken file raises typed and the old
        # calibration stays served (never invalid, never empty).
        monkeypatch.setattr(di, "_FAMILIES", {"old": 1})

        def _broken():
            raise LLMKitConfigurationError("broken data")

        monkeypatch.setattr(di, "_read_and_validate_families", _broken)
        with pytest.raises(LLMKitConfigurationError):
            di.reload_families()
        assert di._FAMILIES == {"old": 1}


class TestDocTruthWaveC:
    """The docstrings must state what the code does -- the doc-truth pins."""

    def test_aclose_names_the_sync_close_quiescent_exception(self):
        doc = __import__("llmkit.client").AsyncLLMClient.aclose.__doc__
        assert "returns quiescent instead" in doc
        assert "no event to join" in doc

    def test_response_schema_names_the_per_model_cloud_gate(self):
        doc = __import__("llmkit.types").ResponseSchema.__doc__
        # The spec-105 per-model law: the gate reads per-model
        # capability (the resolution ladder's live step / the
        # bundled rows); the structured_output=True override
        # passes it.
        assert "per-model" in doc
        assert "structured_output=True" in doc

    def test_map_http_error_names_the_real_override_seam(self):
        doc = LLMProvider._map_http_error.__doc__
        assert "NOT the" in doc
        assert "override :meth:`_http_error`" in doc


class TestRunSyncRunningLoopFace:
    """The sync bridge refuses typed from inside a running loop:
    the asyncio.run constraint named as an LLMKitConfigurationError
    pointing at the async twin, never a raw RuntimeError."""

    def test_run_sync_inside_running_loop_refuses_typed(self):
        import asyncio

        from llmkit.transport import ProviderTransport

        class _P:
            provider_key = "t"

        holder: dict[str, str] = {}

        async def _probe():
            t = ProviderTransport(_P())  # type: ignore[arg-type]
            try:
                # The loop check fires before the coro is ever used.
                t.run_sync(None)
            except LLMKitConfigurationError as e:
                holder["msg"] = str(e)

        asyncio.run(_probe())
        assert "running event" in holder.get("msg", "")
