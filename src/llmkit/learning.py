"""In-memory calibration learner for the token estimator (the "flywheel").

OFF by default (opt-in, process-wide). RAM only: nothing is written to disk; persistence is the
consumer's business. This module is pure state + arithmetic (no llmkit imports); ``llmkit.density`` owns
model-id resolution and the bundled prior.

The learner sees pairs of (raw_estimate, actual_input_tokens), where the raw estimate is the estimator's
output at scale 1.0. Because the denominator is the RAW estimate, the window's ratio of sums IS the scale:
there is no feedback loop (dividing by an already-scaled estimate makes the applied scale settle part-way,
near sqrt(boot x true)).

- window: the most recent MAX_PAIRS pairs, ratio of sums, clamped to CLAMP;
- no prior (unknown model, no seed): nothing is applied until MIN_PAIRS pairs;
- prior (bundled row or consumer seed): counts as PRIOR_WEIGHT pseudo-pairs, fading as real pairs arrive,
  so data is fully in at n >= weight with no cliff.
"""
from __future__ import annotations

import math
import threading
from collections import deque

MIN_PAIRS = 25
MAX_PAIRS = 50
PRIOR_WEIGHT = 10.0
MIN_RAW_TOKENS = 20          # tiny inputs are dominated by the provider's fixed framing overhead
CLAMP = (0.5, 2.0)


def _number(v: object) -> float | None:
    """A finite real number, else None (bool is not a number here)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        # An int too large for float space reads as "not a number":
        # the record/seed path rejects the pair, never a crash.
        return None
    return f if math.isfinite(f) else None


class _Learner:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pairs: dict[str, deque[tuple[float, float]]] = {}
        self._seeds: dict[str, tuple[float, float]] = {}
        self._enabled = False  # opt-in: the consumer turns it on, process-wide

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)

    def is_enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def reset(self) -> None:
        with self._lock:
            self._pairs.clear()
            self._seeds.clear()

    def record(self, key: str | None, raw: object, actual: object) -> bool:
        r, a = _number(raw), _number(actual)
        if not key or r is None or a is None or r < MIN_RAW_TOKENS or a <= 0:
            return False
        with self._lock:
            if not self._enabled:
                return False
            self._pairs.setdefault(key, deque(maxlen=MAX_PAIRS)).append((r, a))
        return True

    def seed(self, key: str, scale: float, weight: float) -> None:
        with self._lock:
            self._seeds[key] = (scale, weight)

    def scale_for(self, key: str | None, bundled: float | None) -> float | None:
        """The learned scale for *key*, or None when nothing should change."""
        if not key:
            return None
        with self._lock:
            if not self._enabled:
                return None
            pairs = self._pairs.get(key)
            n = len(pairs) if pairs else 0
            seed = self._seeds.get(key)
            if seed is not None:
                prior: float | None = seed[0]
                weight = seed[1]
            elif bundled is not None:
                prior, weight = bundled, PRIOR_WEIGHT
            else:
                prior, weight = None, 0.0
            if n == 0:
                # n==0 is the blend's degenerate point: the prior alone
                # (the bundled row is PRIOR_WEIGHT pseudo-pairs per the module law)
                return prior
            if prior is None and n < MIN_PAIRS:
                return None
            assert pairs is not None
            sum_raw = sum(p[0] for p in pairs)
            sum_act = sum(p[1] for p in pairs)
            ratio = min(max(sum_act / sum_raw, CLAMP[0]), CLAMP[1])
            if prior is None:
                return ratio
            w_prior = max(0.0, weight - n)
            return (prior * w_prior + ratio * n) / (w_prior + n)


_LEARNER = _Learner()


def record(key: str | None, raw: object, actual: object) -> bool:
    return _LEARNER.record(key, raw, actual)


def seed(key: str, scale: object, weight: object = PRIOR_WEIGHT) -> None:
    s, w = _number(scale), _number(weight)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError(f"seed scale must be a positive number, got {type(scale).__name__}")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise TypeError(f"seed weight must be a positive number, got {type(weight).__name__}")
    if s is None or s <= 0:
        raise ValueError(f"seed scale must be a positive finite number, got {scale!r}")
    if w is None or w <= 0:
        raise ValueError(f"seed weight must be a positive finite number, got {weight!r}")
    if not key:
        raise ValueError("seed needs a model id")
    _LEARNER.seed(key, s, w)


def scale_for(key: str | None, bundled: float | None) -> float | None:
    return _LEARNER.scale_for(key, bundled)


def reset() -> None:
    _LEARNER.reset()


def set_enabled(enabled: bool) -> None:
    _LEARNER.set_enabled(enabled)


def is_enabled() -> bool:
    return _LEARNER.is_enabled()
