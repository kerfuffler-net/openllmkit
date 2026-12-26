"""Shared single-flight map helpers for the provider seams.

The per-id flight locks stay registered (the metadata seam's law: a
holder's finally never pops, so queued callers serialize behind the
holder and re-check the cache). Registered-forever needs a bound: the
sweep evicts only IDLE entries -- a lock that is not held.
"""

from __future__ import annotations

import threading

from typing import Any

#: Bound for the per-id flight-lock maps (the sibling result caches
#: ride 256; the flight map is bookkeeping, not data, so a smaller
#: page keeps the sweep's registry pass cheap on every call).
SINGLEFLIGHT_MAP_MAX = 64


def _idle_singleflight_sweep(
    inflight: "dict[Any, threading.Lock]", outer_lock: "threading.Lock",
    max_entries: int = SINGLEFLIGHT_MAP_MAX,
) -> None:
    """Evict idle flight-lock entries once the map tops its page.

    A lock whose ``locked()`` is False is idle: no holder, so popping
    it cannot strand a current holder's waiters (the race the
    never-pop law removed -- a HELD lock is never popped). A caller
    racing between its registration and its acquire can still ride a
    popped lock object to completion (it re-checks the cache and
    answers correctly); the residual face is a duplicate round trip
    against a latecomer on the fresh lock, how rarely the page bound
    trips -- the trade the never-pop law accepts over unbounded
    growth. One more hand off window the sweep accepts: CPython's
    Lock.release() hands off to a pending waiter AFTER the lock
    reports unlocked, so locked()==False can still have a queued
    waiter -- same consequence (a correct but duplicate answer),
    same accepted trade.
    """
    # Advisory peek, no lock: a page this far under bound skips the
    # registry pass and its outer acquire entirely (the authoritative
    # check rides the lock below).
    if len(inflight) <= max_entries:
        return
    with outer_lock:
        if len(inflight) <= max_entries:
            return
        for k in [k for k, lock in inflight.items() if not lock.locked()]:
            inflight.pop(k, None)
