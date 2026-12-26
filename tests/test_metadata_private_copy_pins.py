"""The metadata resolved-row cache's private-copy law.

The client-side resolved-row cache is a row door: it stores a private
copy and hands out a private copy at every face, so a caller's
mutation of a returned row can never poison the cached object the
request-path gates (capability, message cap, output cap) read
downstream. A degraded resolve stays cache-less and a legal cached
None rides through uncopied (nothing to copy); these pins hold both
faces.
"""
from __future__ import annotations

import llmkit


def _client(monkeypatch, resolver):
    monkeypatch.setattr(
        "llmkit.model_resolve.resolve_outcome", resolver)
    return llmkit.LLMClient(config=llmkit.ClientConfig(
        default_provider="mock", default_model="mock/test"))


def test_resolved_row_cache_hands_out_private_copies(monkeypatch):
    from llmkit.model_info import ModelInfo
    from llmkit.model_resolve import ResolveOutcome

    row = ModelInfo(id="m1", provider="mock", context_window=131_072,
                    capabilities={"completion": True})

    def fake_resolve(prov, mid, **kw):
        return ResolveOutcome(info=row, degraded=False)

    c = _client(monkeypatch, fake_resolve)
    first = c.resolve_model_info("mock/m1")
    # The first caller mutates his returned row's capabilities face.
    first.capabilities["completion"] = False
    # The cache-hit face serves a private copy: the cached object the
    # request-path gates read stays untouched (the post-init-filled
    # vocabulary rides every face; the pinned key keeps its True).
    second = c.resolve_model_info("mock/m1")
    assert second.capabilities["completion"] is True
    # And the second caller's mutation never reaches the third face.
    second.capabilities["poison"] = True
    third = c.resolve_model_info("mock/m1")
    assert "poison" not in third.capabilities
    third.capabilities["completion"] = False
    fourth = c.resolve_model_info("mock/m1")
    assert fourth.capabilities["completion"] is True


def test_resolved_none_miss_rides_through_uncopied(monkeypatch):
    from llmkit.model_resolve import ResolveOutcome

    def fake_none(prov, mid, **kw):
        return ResolveOutcome(info=None, degraded=False)

    c = _client(monkeypatch, fake_none)
    # A legal not-degraded miss caches None: both faces ride through
    # without a copy (nothing to copy), never an AttributeError from
    # copying the None.
    assert c.resolve_model_info("mock/m1") is None
    assert c.resolve_model_info("mock/m1") is None


def test_concurrent_waiters_receive_private_copies(monkeypatch):
    # The flight-holder's re-check face (what WAITERS receive once
    # the holder finishes): one fetch serves every caller, and every
    # served face is a private copy -- no two callers share an
    # instance, and neither the stored cached row nor the ladder's
    # row is handed out by identity (the concurrent arm of the
    # private-copy law).
    import threading
    import time as _time

    from llmkit.model_info import ModelInfo
    from llmkit.model_resolve import ResolveOutcome

    row = ModelInfo(id="m1", provider="mock", context_window=131_072)

    calls = []
    release = threading.Event()

    def slow_resolve(prov, mid, **kw):
        calls.append(1)
        release.wait(5)
        return ResolveOutcome(info=row, degraded=False)

    c = _client(monkeypatch, slow_resolve)
    results = []

    def worker():
        results.append(c.resolve_model_info("mock/m1"))

    holder = threading.Thread(target=worker)
    holder.start()
    _time.sleep(0.15)
    waiters = [threading.Thread(target=worker) for _ in range(3)]
    for w in waiters:
        w.start()
    _time.sleep(0.15)
    release.set()
    holder.join(5)
    for w in waiters:
        w.join(5)
    # One fetch serves every caller (the single-flight law).
    assert calls == [1]
    # Every face is a private copy: the four callers hold four
    # distinct instances, and neither the stored cached row nor the
    # ladder's row rides any of them.
    assert len(results) == 4
    returned = [id(r) for r in results]
    assert len(set(returned)) == 4
    stored = c._resolved_model_info[("mock", "m1")]
    assert id(stored) not in returned and id(row) not in returned
