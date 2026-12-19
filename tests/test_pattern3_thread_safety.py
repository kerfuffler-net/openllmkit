"""Regression pins for module-level mutable state / thread-safety.

Pinned behaviors:

- providers.__init__: concurrent first access to the registry runs
  the populate loop exactly once.

- model_info.get_lookup: concurrent first access for a provider
  builds exactly one ModelInfoLookup (the canonical singleton).

- openai convert: the lookup-construction race lives in the
  canonical singleton (pinned by the get_lookup test); the module
  keeps only the confirmed-frozenset prefix cache.

- ModelInfoLookup.load_succeeded(): public load-state accessor;
  openai convert does not reach into the private cache.
"""

from __future__ import annotations

import threading
from pathlib import Path

from llmkit.model_info import ModelInfoLookup


# --- registry population race -----------------------------------------


def test_registry_populate_runs_once_under_race():
    """Two+ threads racing the first build_provider must trigger the
    populate loop exactly once (find_spec called once per key)."""
    import llmkit.providers as prov

    provider_mods = {mod for mod, _cls in prov._REGISTRY_IMPORTS.values()}
    orig_find_spec = prov.importlib.util.find_spec
    spec_calls = []

    def counting_find_spec(name):
        # Count only find_spec calls for the provider modules: other
        # modules imported transitively during the population may call
        # find_spec for their own names, which is not the loop's work.
        if name in provider_mods:
            spec_calls.append(name)
        return orig_find_spec(name)

    # Snapshot populated registry, clear it, race, restore.
    snapshot = dict(prov.PROVIDER_REGISTRY)
    try:
        prov.PROVIDER_REGISTRY.clear()
        prov.importlib.util.find_spec = counting_find_spec

        errors = []
        barrier = threading.Barrier(8)

        def worker():
            try:
                barrier.wait()
                prov._populate_registry()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, errors
        # Exactly one pass through the loop: each provider module's
        # find_spec called exactly once.
        assert sorted(spec_calls) == sorted(provider_mods), (
            f"provider find_spec calls {sorted(spec_calls)} != "
            f"{sorted(provider_mods)}; the populate loop ran more "
            f"than once (M12 race)."
        )
        # openai resolved to the real class, not a stub.
        cls = prov.PROVIDER_REGISTRY["openai"]
        assert not hasattr(cls, "_reason"), "openai resolved to a stub"
    finally:
        prov.importlib.util.find_spec = orig_find_spec
        # Restore exactly what was there (don't mutate the live registry).
        prov.PROVIDER_REGISTRY.clear()
        prov.PROVIDER_REGISTRY.update(snapshot)


# --- M15: ModelInfoLookup singleton race (canonical: model_info) -----------


def test_get_lookup_builds_once_under_race():
    """Concurrent first get_lookup('openai') calls must construct
    exactly one ModelInfoLookup instance and all return it (M13/M15)."""
    import llmkit.model_info as mi

    orig_lookup_cls = mi.ModelInfoLookup
    constructions = []

    class CountingLookup(ModelInfoLookup):
        def __init__(self, provider: str) -> None:
            constructions.append(provider)
            super().__init__(provider)

    snapshot = dict(mi._lookups)
    try:
        mi._lookups.clear()
        mi.ModelInfoLookup = CountingLookup

        errors = []
        results = []
        barrier = threading.Barrier(8)

        def worker():
            try:
                barrier.wait()
                results.append(mi.get_lookup("openai"))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, errors
        assert len(constructions) == 1, (
            f"ModelInfoLookup built {len(constructions)} times, expected 1 "
            f"(M15 race)."
        )
        # Every thread got the same instance.
        assert len(set(id(r) for r in results)) == 1
    finally:
        mi.ModelInfoLookup = orig_lookup_cls
        mi._lookups.clear()
        mi._lookups.update(snapshot)


# --- M28: openai convert no longer owns a lookup/first-load lock -----------


def test_openai_convert_has_no_local_lookup_or_lock():
    """M28/M13: the construction race now lives in
    model_info.get_lookup (pinned by the M15 test above). The openai
    convert module must not keep its own lookup instance or
    first-load lock -- that was the pre-M13 duplicate-lookup state
    (two unlocked first-load sections each building a fresh
    ModelInfoLookup)."""
    from llmkit.providers.openai import convert as conv

    assert not hasattr(conv, "_reasoning_prefixes_lookup")
    assert not hasattr(conv, "_default_max_tokens_lookup")
    assert not hasattr(conv, "_reasoning_prefixes_lock")
    # Schema 4: no module-level prefix cache; the row flag is read per call.
    assert not hasattr(conv, "_reasoning_prefixes")
    assert conv._is_reasoning_model("o3") is True


# --- M29: load_succeeded() accessor ------------------------------------------


def test_load_succeeded_state_machine():
    """load_succeeded() is the public load-state accessor:
    False before a successful load, True after one, False again after
    a failed load (retry semantics preserved)."""
    lookup = ModelInfoLookup("openai")
    # Fresh: nothing committed yet.
    assert lookup.load_succeeded() is False

    # Successful load commits the cache.
    info = lookup.lookup("gpt-5")
    assert info is not None
    assert lookup.load_succeeded() is True


def test_load_succeeded_false_after_failed_load(tmp_path):
    """A failed load leaves load_succeeded() False and the next access
    retries (the semantics _get_reasoning_prefixes depends on). The key
    is unregistered: an implemented
    provider's missing bundle fails LOUD, so the silent-retry contract
    is pinned on the no-bundle-expected side."""
    lookup = ModelInfoLookup("round16-unregistered-double")
    orig_data_path = lookup._data_path
    lookup._data_path = lambda: Path("/nonexistent/round16-unregistered-double_models.json")
    try:
        # lookup() triggers the failed load; it must not raise.
        assert lookup.lookup("anything") is None
        assert lookup.load_succeeded() is False

        # Recovery: after the file is reachable again, a fresh load
        # succeeds and the accessor flips back to True. A minimal valid
        # bundle for THIS key (its declared provider must agree with the
        # load key -- a mismatched declaration is a hard error).
        import json as _json
        good = tmp_path / "bundle.json"
        good.write_text(_json.dumps({
            "schema_version": 4,
            "provider": "round16-unregistered-double",
            "defaults": {"completion": True},
            "error_taxonomy": {"billing_codes": [], "billing_phrases": []},
            "models": {},
        }))
        lookup._data_path = lambda: good
        # load_succeeded() is a passive cache check: the retry load is
        # triggered by the next lookup, not by the accessor.
        assert lookup.lookup("anything") is None  # empty catalog: no rows
        assert lookup.load_succeeded() is True
    finally:
        lookup._data_path = orig_data_path


def test_openai_convert_does_not_reach_into_private_cache():
    """M29 (re-targeted, one ladder): openai convert reads the reasoning flag from the resolved row."""
    import inspect

    import llmkit.providers.openai.convert as conv

    src = inspect.getsource(conv._is_reasoning_model)
    assert "_cache" not in src
    assert "info.reasoning_model" in src
    assert "get_lookup" not in src
