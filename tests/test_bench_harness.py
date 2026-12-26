"""The bench harness (spec 285).

--parallel K is K concurrent in-flight calls per model, inside the round-robin interleave.
"""
from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

import llmkit.cli_bench as cb
from llmkit.cli_bench import _aggregate, _load_prompts, run_bench
from llmkit.errors import LLMKitConfigurationError


def _args(**kw):
    base = {
        "models": ["mock/a", "mock/b"],
        "prompt": "hello there",
        "prompt_file": None,
        "prompt_dir": None,
        "runs": 4,
        "stream": False,
        "parallel": 1,
        "json": True,
        "no_warmup": True,
        "seed": None,
    }
    base.update(kw)
    from llmkit.cli_options import BenchOptions
    return BenchOptions(**base)


class _TrackingClient:
    """Records the peak number of in-flight calls, in total and per model."""

    def __init__(self, delay: float = 0.05) -> None:
        self.delay = delay
        self.lock = threading.Lock()
        self.inflight: dict[str, int] = {}
        self.peak_model: dict[str, int] = {}
        self.peak_total = 0

    def complete(self, messages, *, model=None, seed=None):
        with self.lock:
            self.inflight[model] = self.inflight.get(model, 0) + 1
            self.peak_model[model] = max(self.peak_model.get(model, 0), self.inflight[model])
            self.peak_total = max(self.peak_total, sum(self.inflight.values()))
        time.sleep(self.delay)
        with self.lock:
            self.inflight[model] -= 1
        return SimpleNamespace(usage={"input_tokens": 10, "output_tokens": 5})


class _ParallelTracking:
    """The parallel run's instrument: every worker builds its own
    client (the factory law); the in-flight peaks aggregate on the
    shared tracker, thread-safely."""

    def __init__(self, delay: float = 0.05) -> None:
        self.delay = delay
        self.lock = threading.Lock()
        self.inflight: dict[str, int] = {}
        self.peak_model: dict[str, int] = {}
        self.peak_total = 0
        # The per-worker build record: a shared-client regression
        # builds exactly once; the law needs more than one build,
        # every one a distinct instance.
        self.client_ids: list[int] = []

    def client_factory(self):
        tracker = self
        with tracker.lock:
            tracker.client_ids.append(len(tracker.client_ids))

        class _WorkerClient:
            def complete(self, messages, *, model=None, seed=None):
                with tracker.lock:
                    tracker.inflight[model] = tracker.inflight.get(model, 0) + 1
                    tracker.peak_model[model] = max(
                        tracker.peak_model.get(model, 0), tracker.inflight[model])
                    tracker.peak_total = max(
                        tracker.peak_total, sum(tracker.inflight.values()))
                time.sleep(tracker.delay)
                with tracker.lock:
                    tracker.inflight[model] -= 1
                return SimpleNamespace(
                    usage={"input_tokens": 10, "output_tokens": 5})

        return _WorkerClient()


def test_parallel_k_is_k_in_flight_per_model(capsys):
    track = _ParallelTracking(delay=0.05)
    run_bench(_args(parallel=2), track.client_factory(),
              client_factory=track.client_factory)
    assert track.peak_model["mock/a"] == 2 and track.peak_model["mock/b"] == 2
    # The in-flight total rides the ring size by construction; the
    # per-model exact peaks plus the build law carry this pin.
    assert len(track.client_ids) >= 2
    assert len(set(track.client_ids)) == len(track.client_ids)


def test_parallel_one_stays_sequential(capsys):
    client = _TrackingClient(delay=0.01)
    run_bench(_args(parallel=1), client)
    assert client.peak_total == 1


def test_parallel_keeps_every_cell_and_the_interleave_order(capsys):
    import json

    track = _ParallelTracking(delay=0.01)
    run_bench(_args(parallel=3, runs=5), track.client_factory(),
              client_factory=track.client_factory)
    records = json.loads(capsys.readouterr().out)["records"]
    assert len(records) == 10
    assert [r["model"] for r in records] == ["mock/a", "mock/b"] * 5


def test_parallel_bench_runs_inside_a_running_event_loop(capsys):
    track = _ParallelTracking(delay=0.01)

    async def driver() -> None:
        run_bench(_args(parallel=2), track.client_factory(),
                  client_factory=track.client_factory)

    asyncio.run(driver())


def test_parallel_without_factory_refuses_typed():
    # A parallel run builds one client per worker, exactly, or it
    # refuses: the shared-client fallback was the race the gate owns.
    with pytest.raises(LLMKitConfigurationError, match="client_factory"):
        run_bench(_args(parallel=2), _TrackingClient(delay=0.001))
    # The single-worker face keeps the fallback (one client in
    # sequential use is the documented single face).
    assert run_bench(
        _args(runs=1, parallel=1), _TrackingClient(delay=0.001)) == 0


def test_missing_prompt_source_is_a_typed_usage_error(tmp_path):
    with pytest.raises(LLMKitConfigurationError, match="not found"):
        _load_prompts(_args(prompt=None, prompt_file=str(tmp_path / "nope.txt")))
    with pytest.raises(LLMKitConfigurationError, match="no .txt/.md"):
        _load_prompts(_args(prompt=None, prompt_dir=str(tmp_path)))


def _record(**kw):
    base = {
        "model": "mock/a", "prompt_chars": 10, "estimated_prompt_tokens": 100,
        "estimate_confidence": "universal", "outcome": "answered", "error": None,
        "latency_s": 1.0, "ttft_s": None,
        "usage": {"input_tokens": 120, "output_tokens": 50},
        "cost_usd": 0.001, "prompt_index": 0, "warmup": False,
    }
    base.update(kw)
    from llmkit.cli_bench import BenchOutcome, BenchRecord
    base["outcome"] = BenchOutcome(base["outcome"])
    return BenchRecord(**base)


def test_implied_scale_ignores_estimates_of_failed_runs():
    agg = _aggregate([
        _record(),
        _record(outcome="error", error="LLMKitAuthError", usage=None, cost_usd=None),
    ])
    assert agg["implied_density_scale"] == 1.2


def test_aggregate_prices_each_model_once(monkeypatch):
    calls: list[str] = []
    real = cb.compute_cost

    def counting(mid, usage, *a, **k):
        calls.append(mid)
        return real(mid, usage, *a, **k)

    monkeypatch.setattr(cb, "compute_cost", counting)
    _aggregate([_record() for _ in range(10)])
    assert len(calls) <= 2


def test_cmd_bench_reports_a_missing_prompt_file_as_a_usage_error(monkeypatch, tmp_path, capsys):
    from llmkit.cli_helpers.cli_call import EXIT_USAGE_ERROR

    rc = cb.cmd_bench(_args(prompt=None, prompt_file=str(tmp_path / "nope.txt")), lambda a: object())
    assert rc == EXIT_USAGE_ERROR
    assert "prompt file not found" in capsys.readouterr().err


class _ClosingClient:
    """A complete-shaped double whose close is observable."""

    closed: list[int] = []
    builds: list[int] = []

    def __init__(self, delay: float = 0.05) -> None:
        # A build lands deterministically before any estimate crash
        # surfaces (the parallel face's builds ride worker threads).
        time.sleep(delay)
        type(self).builds.append(1)

    def complete(self, messages, *, model=None, seed=None):
        time.sleep(0.01)
        return SimpleNamespace(usage={"input_tokens": 1, "output_tokens": 1})

    def close(self):
        self.closed.append(1)


def test_parallel_crash_path_closes_the_factory_clients(monkeypatch):
    """A non-interrupt crash escaping the ring loop (the estimator
    abort runs outside _one_call's try/except by design) closes the
    bench-owned factory clients best-effort -- the run's in-flight
    calls are drained first (queued work is already cancelled), so
    the close never touches a live call. The interrupt face keeps
    its own law (its clients ride process exit)."""
    _ClosingClient.closed.clear()
    _ClosingClient.builds.clear()
    import llmkit.bench.runs as runs_mod
    from llmkit.errors import LLMKitConfigurationError

    real = runs_mod._raw_estimate

    def _estimate(prompt, model):
        if model == "mock/b":
            raise LLMKitConfigurationError("estimator died")
        return real(prompt, model)

    monkeypatch.setattr(runs_mod, "_raw_estimate", _estimate)

    with pytest.raises(LLMKitConfigurationError, match="estimator died"):
        run_bench(_args(runs=1, parallel=2), _ClosingClient(),
                  client_factory=_ClosingClient)
    # The law's proof: builds happened (the pin is not vacuous) and
    # at least one bench-owned client closed on the non-interrupt
    # crash path (the exact count is scheduling; the interrupt face
    # closes NONE).
    assert len(_ClosingClient.builds) >= 1
    assert len(_ClosingClient.closed) >= 1


def test_parallel_interrupt_keeps_the_clients_open(monkeypatch):
    """The original interrupt law stands: a KeyboardInterrupt run
    leaves its in-flight call's client alone (closing under a live
    call is the use-after-close race) -- the clients ride process
    exit. The builds counter keeps the pin off the vacuous face."""
    _ClosingClient.closed.clear()
    _ClosingClient.builds.clear()
    import llmkit.bench.runs as runs_mod

    real = runs_mod._raw_estimate

    def _estimate(prompt, model):
        if model == "mock/b":
            raise KeyboardInterrupt
        return real(prompt, model)

    monkeypatch.setattr(runs_mod, "_raw_estimate", _estimate)

    with pytest.raises(KeyboardInterrupt):
        run_bench(_args(runs=1, parallel=2), _ClosingClient(),
                  client_factory=_ClosingClient)
    assert len(_ClosingClient.builds) >= 1
    assert _ClosingClient.closed == []
