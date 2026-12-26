"""The bench execution stage.

The driver run_bench and one measured call: warmup first, the
round-robin interleave (prompt-major, run, model -- server weather
hits every model evenly), the serial/parallel split with the
worker ring, per-worker clients, and the interrupt-safe teardown.
"""

from __future__ import annotations

import datetime
import json
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from typing import Any, Callable, Iterator

from llmkit.cli_options import BenchOptions
from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError
from llmkit.messages import Message, Role
from llmkit.pricing import compute_cost

from .planning import _load_prompts, _raw_estimate
from .pricing import _pricing_of
from .reports import (
    BenchOutcome,
    BenchRecord,
    _aggregate,
    _per_cell,
    _print_human,
    exit_policy,
)


# The parallel bench's worker-pool ceiling: a wide --parallel x model
# list queues within this bound instead of spawning ring-size threads.
_MAX_BENCH_WORKERS = 32


def _one_call(
    client: Any,
    model: str,
    prompt: str,
    *,
    stream: bool,
    seed: int | None,
    prices: dict[str, Any] | None = None,
) -> BenchRecord:
    """One measured call. Returns the BenchRecord (outcome, latency,
    ttft?, usage, cost, estimate). Failures are results: ANY
    exception's class lands in the record, never a crash -- worker
    exceptions are results too. KeyboardInterrupt still propagates:
    it derives from BaseException and is the user's interrupt, not a
    failure. The density estimate rides BEFORE the call window and
    its failure aborts loud: a broken estimator fails every cell
    identically, so the run stops before spending the bench budget."""
    messages = [Message(Role.USER, prompt)]
    est = _raw_estimate(prompt, model)

    start = time.perf_counter()
    outcome = BenchOutcome.ANSWERED
    error: str | None = None
    first_chunk_at: float | None = None
    latency_s: float | None = None
    ttft_s: float | None = None
    usage: dict[str, Any] | None = None
    cost_usd: float | None = None
    try:
        if not stream:
            resp = client.complete(messages, model=model, seed=seed)
            latency_s = time.perf_counter() - start
            usage = _validated_usage(resp.usage)
        else:
            for chunk in client.complete_stream(
                messages, model=model, seed=seed,
            ):
                if first_chunk_at is None:
                    first_chunk_at = time.perf_counter()
                if chunk.usage:
                    usage = _validated_usage(chunk.usage)
            latency_s = time.perf_counter() - start
            ttft_s = (
                first_chunk_at - start if first_chunk_at is not None else None
            )
    except Exception as e:
        # Failures are results: the exception class (LLMKitAuthError,
        # LLMKitRateLimitError, a RuntimeError from a worker bug, ...)
        # lands in the record; the cell reports the failure, bench
        # keeps running.
        outcome = BenchOutcome.ERROR
        error = type(e).__name__
        latency_s = time.perf_counter() - start
        # ttft rides the same window: a mid-stream failure may have
        # seen its first chunk already.
        ttft_s = (
            first_chunk_at - start if first_chunk_at is not None else None
        )
    else:
        # Pricing resolves OUTSIDE the measurement: a pricing-desk
        # error is never a call failure -- the call answered (usage
        # and latency already recorded) and the cost face stays None,
        # which the aggregation counts as an unpriced call. Never a
        # guessed zero.
        try:
            prices_row = _pricing_of(client, model, prices)
            cost_usd = compute_cost(prices_row, usage)
        except Exception:
            cost_usd = None
    return BenchRecord(
        model=model,
        prompt_chars=len(prompt),
        estimated_prompt_tokens=est.tokens,
        estimate_confidence=est.confidence,
        outcome=outcome,
        error=error,
        latency_s=latency_s,
        ttft_s=ttft_s,
        usage=usage,
        cost_usd=cost_usd,
    )


def _validated_usage(usage: Any) -> dict[str, Any] | None:
    """The store gate for the provider's usage row: a mapping
    passes, ``None`` passes (no usage reported), anything else
    refuses typed at the store -- the report readers' mapping
    assumption holds by construction, never at report time."""
    if usage is None:
        return None
    if not isinstance(usage, dict):
        raise LLMKitRequestError(
            f"bench: provider usage is {type(usage).__name__}, "
            "not a mapping (provider shape drift)")
    return usage


def _resolve_pkg_version() -> str:
    """The package version, resolved at report time (never at
    import): the one bench face that stamps the JSON version row."""
    from llmkit import __version__

    return __version__


def run_bench(opts: BenchOptions, client: Any, *, client_factory: Callable[[], Any] | None = None) -> int:
    """Drive the bench and print the report.

    ``parallel > 1`` builds one client per worker through
    ``client_factory`` (the client is not thread-safe by contract);
    a factory-less parallel run refuses typed before any provider
    spend."""
    models: list[str] = opts.models
    # One bench-level pricing memo: the per-call cost faces, the
    # aggregation rates memo, and the rollups all share it -- one
    # resolve_model_info call per unique model id across the run.
    prices: dict[str, Any] = {}
    if not models:
        # The header density estimates ride models[0]; an empty model
        # list is the caller's mistake and dies at the door -- a typed
        # config error, the same convention _load_prompts rides (the
        # bench entry point reports it as a usage error, exit 2).
        raise LLMKitConfigurationError("bench needs at least one model")
    prompts = _load_prompts(opts)
    runs: int = max(1, opts.runs)
    if opts.parallel <= 0:
        print(f"note: --parallel {opts.parallel} clamps to 1 (serial)",
              file=sys.stderr)
    parallel: int = max(1, opts.parallel)

    # Header: per-prompt density estimates (free, contextual, and
    # a CLI demo of the estimator).
    header = []
    for i, p in enumerate(prompts):
        est = _raw_estimate(p, models[0])
        header.append({
            "prompt_index": i,
            "chars": len(p),
            "estimated_tokens": est.tokens,
            # The estimate's calibration
            # tier rides the header (the spec's example promised it; the
            # record-level estimate_confidence already existed).
            "estimate_confidence": est.confidence,
        })

    all_records: list[BenchRecord] = []
    warmup_records: list[BenchRecord] = []

    # One invoke-and-stamp body shared by the warmup loop, the serial
    # loop, and the parallel _call closure: call _one_call with the
    # bench's (stream, seed), then stamp the run's prompt_index/warmup
    # marks. The client rides as an argument: the parallel workers each
    # build their own instance (the client is not thread-safe by
    # contract; usage accumulators and connection pools would race under
    # shared threads), the serial paths ride the bench client.
    # The frozen record is copied via dataclasses.replace -- a
    # conscious copy, never an in-place mutation (a record is a
    # measurement; nothing downstream may quietly edit a cell).
    def _stamped_call(
        client: Any,
        cell: tuple[int, str, str], *, warmup: bool
    ) -> BenchRecord:
        prompt_index, model, prompt = cell
        r = _one_call(
            client, model, prompt,
            stream=opts.stream, seed=opts.seed, prices=prices,
        )
        if warmup:
            return replace(r, warmup=True)
        return replace(r, prompt_index=prompt_index)

    def _run_warmup() -> None:
        """One warmup pass, excluded from stats: serial runs equalize
        cache state; PARALLEL measured cells ride the per-worker
        clients (each worker's first call is its cold-cache face,
        reported by the same records). Per-branch placement: a
        refusable parallel run burns no warmup calls."""
        if opts.no_warmup:
            return
        for prompt_index, prompt in enumerate(prompts):
            for model in models:
                warmup_records.append(
                    _stamped_call(client, (prompt_index, model, prompt), warmup=True))

    # Round-robin interleave: prompt-major, then run, then model --
    # cell k of model A, then cell k of model B. Server weather
    # (load spikes, rate limits) hits every model evenly.
    def _iter_cells() -> Iterator[tuple[int, str, str]]:
        for prompt_index, prompt in enumerate(prompts):
            for _ in range(runs):
                for model in models:
                    yield prompt_index, model, prompt

    cells = list(_iter_cells())
    if parallel <= 1:
        _run_warmup()
        for cell in cells:
            all_records.append(_stamped_call(client, cell, warmup=False))
    else:
        if client_factory is None:
            raise LLMKitConfigurationError(
                "--parallel > 1 needs a client_factory: the bench builds "
                "one client per worker thread (the client is not "
                "thread-safe by contract -- usage accumulators, provider "
                "caches, connection pools race under shared threads); "
                "ride cmd_bench's factory or pass your own builder")
        worker_factory = client_factory
        _run_warmup()

        # --parallel K is K in-flight calls PER MODEL. A ring is K consecutive
        # runs of every model (cells are already run-major, model-minor), fired
        # together; rings run one after another, so every model sees the same
        # server weather. Plain threads: no event loop is needed, so bench also
        # works from inside a running loop.
        ring_size = parallel * len(models)
        # Workers cap at _MAX_BENCH_WORKERS: a wide --parallel x model
        # list queues within the bound instead of spawning ring-size
        # threads; rings still slice by the full ring.
        max_workers = min(ring_size, _MAX_BENCH_WORKERS)

        def _call(cl: Any, cell: tuple[int, str, str]) -> BenchRecord:
            return _stamped_call(cl, cell, warmup=False)

        # Per-worker clients: the client is not thread-safe by
        # contract (usage accumulators, provider caches, connection
        # pools would race under shared threads). The factory builds
        # one client per worker thread (reused across its cells, so
        # per-worker cache state stays warm) and its products close
        # with the pool. A factory-less parallel run is refused at
        # the gate above; every parallel worker builds its own
        # client here.
        _pool_lock = threading.Lock()
        built: list[Any] = []

        def _tracked_make() -> Any:
            cl = worker_factory()
            # The append rides the run-scoped lock: CPython makes
            # list.append atomic in practice, but the cleanup read
            # below pairs with it -- the same care the ExitStack's
            # own lock takes.
            with _pool_lock:
                built.append(cl)
            return cl
        _local = threading.local()

        def _call_bound(cell: tuple[int, str, str]) -> BenchRecord:
            _, model, prompt = cell
            try:
                # Only the lazy build rides this arm: __call delegates
                # to _one_call, whose failure-is-a-result boundary is
                # the caller's own report shape.
                cl = getattr(_local, "cl", None)
                if cl is None:
                    cl = _local.cl = _tracked_make()
            except Exception as factory_err:
                # A factory failure is a DATA cell: the worker's lazy
                # build rides outside _one_call's own boundary, so
                # this wrapper records the outcome instead of
                # aborting the run (BaseException -- the user's
                # interrupt -- passes through and abandons the bench).
                # The cell tuple carries the prompt: chars are data even
                # on a failed build (no estimator ran on this arm -- the
                # n/a estimate fields stay).
                return BenchRecord(
                    model=model, prompt_chars=len(prompt),
                    estimated_prompt_tokens=0,
                    estimate_confidence="n/a",
                    outcome=BenchOutcome.ERROR,
                    error=f"client factory failed: {factory_err}",
                    latency_s=None, ttft_s=None, usage=None,
                    cost_usd=None, prompt_index=cell[0],
                )
            return _call(cl, cell)

        pool = ThreadPoolExecutor(max_workers=max_workers)
        settled_clean = True
        interrupted = False
        try:
            for i in range(0, len(cells), ring_size):
                all_records.extend(pool.map(_call_bound, cells[i:i + ring_size]))
            pool.shutdown(wait=True)
        except BaseException as e:
            # The user's interrupt -- or any exception escaping the
            # ring loop -- abandons the bench instead of letting
            # executor teardown drain every queued future first (an
            # interrupt must feel immediate, not batch-shaped, and a
            # crash path must not hang on the drain): queued calls
            # are cancelled and only the in-flight call runs out
            # before the process can exit.
            interrupted = isinstance(e, (KeyboardInterrupt, SystemExit))
            settled_clean = False
            pool.shutdown(wait=False, cancel_futures=True)
            if not interrupted:
                # A crashed run still drains its in-flight calls
                # (queued work is already cancelled; running work
                # finishes) so the finally's close never touches a
                # live call -- the use-after-close race stays dead
                # on every close path. An interrupt keeps the
                # immediate-feel law: no drain wait, no close.
                pool.shutdown(wait=True)
            raise
        finally:
            # The factory's products close with the pool (they are
            # bench-owned); the caller's own client is never closed
            # here. A settled pool
            # closes under the run-scoped lock; a crashed run
            # drained its in-flight calls in the except arm, so its
            # close is race-free too. An interrupted run closes
            # NOTHING: the interrupt must feel immediate, its
            # in-flight call runs out on its own, and its clients
            # ride process exit.
            if settled_clean or not interrupted:
                # The close snapshot pairs with the tracked append's
                # lock: every factory product the workers registered
                # is closed exactly once, under the same run-scoped
                # lock that guarded the appends.
                with _pool_lock:
                    snapshot = list(built)
                for cl in snapshot:
                    _close = getattr(cl, "close", None)
                    if not callable(_close):
                        continue
                    try:
                        _close()
                    except Exception:
                        # One failing close never starves the remaining
                        # workers' closes: each close runs independently.
                        pass

    # Aggregate: per (model, prompt) cell + per-model rollup. The
    # frozen records serialize through asdict at this report edge
    # only -- every consumer below the report reads typed fields.
    per_cell = _per_cell(all_records)
    cell_aggregates = {
        (model, prompt_index): _aggregate(recs, client, prices)
        for (model, prompt_index), recs in sorted(per_cell.items())
    }
    per_model: dict[str, list[BenchRecord]] = {}
    for r in all_records:
        per_model.setdefault(r.model, []).append(r)
    model_aggregates = {
        model: _aggregate(recs, client, prices)
        for model, recs in sorted(per_model.items())
    }

    report: dict[str, Any] = {
        "version": _resolve_pkg_version(),
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "config": {
            "models": models,
            "runs": runs,
            "parallel": parallel,
            # Workers-per-model disclosure: the pool shares its
            # _MAX_BENCH_WORKERS ceiling across the ring.
            "effective_parallel": min(
                parallel, max(1, _MAX_BENCH_WORKERS // max(1, len(models)))
            ),
            "stream": opts.stream,
            "warmup": not opts.no_warmup,
            "seed": opts.seed,
        },
        "prompt_estimates": header,
        "cells": cell_aggregates,
        "models": model_aggregates,
        "records": [asdict(r) for r in all_records],
        "warmup_records": [asdict(r) for r in warmup_records],
    }

    if opts.json:
        # default=str keeps provider- or record-borne oddities
        # (bytes, datetimes, arbitrary objects) from raising inside
        # the report dump: the row rides str() instead. Tuple dict
        # keys have no default hook -- the cell key serializes to its
        # display spelling HERE (one home); the typed tuple stays the
        # report's internal face.
        json.dump(
            {**report, "cells": {
                f"{model}|{prompt_index}": agg
                for (model, prompt_index), agg in report["cells"].items()
            }},
            sys.stdout, indent=2, default=str)
        print()
    else:
        _print_human(report)
    # The exit
    # decision reads the records through exit_policy -- failures
    # stay data in the report, but CI reads the truth (all-failed
    # is not success). Warmup records are excluded: their outcome
    # stays data in the JSON report, but the exit code reads the
    # measured runs only.
    return exit_policy(all_records)
