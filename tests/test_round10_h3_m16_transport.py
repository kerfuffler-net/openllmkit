"""Operation leases (drain-with-timeout) and cached Runner pins."""
import threading
import time

from llmkit.transport import ProviderTransport


class _P:
    import logging
    _log = logging.getLogger("llmkit.test")
    provider_key = "t"
    timeout = 5.0


def _t():
    return ProviderTransport(_P())  # type: ignore[arg-type]


async def _one():
    return 1


def test_runner_cached_per_thread_and_closed():
    t = _t()
    assert t.run_sync(_one()) == 1
    r1 = t._thread_runner()
    assert t.run_sync(_one()) == 1
    assert t._thread_runner() is r1
    t._close_runners()
    assert t._runners == {}


def test_runners_are_per_thread():
    t = _t()
    seen = []

    def work():
        t.run_sync(_one())
        seen.append(t._thread_runner())

    th = threading.Thread(target=work)
    th.start()
    th.join()
    assert t.run_sync(_one()) == 1
    assert seen[0] is not t._thread_runner()
    t._close_runners()


def test_lease_counts_and_drain_waits():
    t = _t()
    started = threading.Event()
    release = threading.Event()

    def hold():
        with t.lease("sync"):
            started.set()
            release.wait(2)

    th = threading.Thread(target=hold)
    th.start()
    started.wait(2)
    assert t._ops["sync"] == 1
    threading.Timer(0.2, release.set).start()
    t0 = time.monotonic()
    assert t._drain("sync", timeout=2.0) is True
    assert time.monotonic() - t0 >= 0.15
    th.join()
    assert t._ops["sync"] == 0


def test_drain_times_out_with_stragglers():
    t = _t()
    with t.lease("async"):
        assert t._drain("async", timeout=0.1) is False
    assert t._ops["async"] == 0


def test_held_async_client_reports_live_client_only():
    t = _t()
    # The held read never allocates: a transport that never went
    # async reads as None (the lazy async_client() call is the only
    # door that creates the client).
    assert t.held_async_client() is None


def test_held_async_client_none_after_aclose():
    t = _t()
    import asyncio

    async def _open_close():
        client = t.async_client()
        assert t.held_async_client() is client
        await t.aclose()
        # A closed client is not a held resource.
        assert t.held_async_client() is None

    asyncio.run(_open_close())