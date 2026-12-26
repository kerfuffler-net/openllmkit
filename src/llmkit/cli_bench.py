"""The ``bench`` subcommand: real numbers for a series
of model calls.

A measurement harness over one or more models running the same
task(s) N times -- the every-time hack-together benchmark script,
made first-class. CLI-only, public API only: bench calls
``complete``/``complete_stream`` exactly as a consumer would, so
its numbers are the numbers a real caller gets.

The bench contract:
- Prompt sources: --prompt inline; --prompt-file = the ENTIRE
  file is one prompt; --prompt-dir = one prompt per file; a
  built-in default when no source.
- Round-robin interleave across models: the default and ONLY
  execution order (server weather hits every model evenly).
- Warmup call per (model, prompt), excluded from stats;
  --no-warmup escape.
- TTFT under --stream only; end-to-end tokens/sec (whole-call
  window) from reported usage;
  failures are results (typed error classes, failure counts).
- Median + p10/p90; means never alone; cost/cache are sums.
- Cache column from TokenUsage; honest '-' where a provider
  is silent.
- Per-prompt density estimates in the header (density.py).
- --json carries estimate/actual token pairs per run: the
  report IS the estimator's calibration row (sum(actual) /
  sum(estimate) = the density_scale knob).
"""

from __future__ import annotations

import argparse
from typing import Any, Callable, Iterator

from llmkit.cli_helpers.cli_call import (
    EXIT_OK,
    EXIT_PROVIDER_ERROR,
    cli_handle_error_debug,
)
from llmkit.cli_options import BenchOptions, ProviderOptions
from llmkit.density import TokenEstimate, bundled_scale, estimate_tokens, learned_scale
from llmkit.errors import LLMKitConfigurationError
from llmkit.messages import Message, Role
from llmkit.pricing import compute_cost


# ---------------------------------------------------------------------------
# THE SEAL: the bench stages moved to the ``llmkit.bench`` package --
# planning (prompt sources + the estimator row), pricing (the shared
# memo), reports (the typed record core + aggregation + the report
# faces), runs (the drive). Every historically importable name
# re-exports here (the import face stays byte-stable for cli.py,
# cli_parser.py, and the test pins).
# ---------------------------------------------------------------------------
from llmkit.bench.planning import (
    _DEFAULT_PROMPT,
    _load_prompts,
    _raw_estimate,
)
from llmkit.bench.pricing import (
    _PRICES_LOCK,
    _bare_model,
    _pricing_of,
)
from llmkit.bench.reports import (
    _MEDIAN_QUANTILE,
    _P10_QUANTILE,
    _P90_QUANTILE,
    _percentile,
    _stats,
    BenchOutcome,
    BenchRecord,
    exit_policy,
    _aggregate,
    _per_cell,
    _fmt_stats,
    _print_human,
)
from llmkit.bench.runs import (
    _MAX_BENCH_WORKERS,
    _one_call,
    run_bench,
)

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # The re-export spell checked (pyflakes/mypy) while the runtime
    # face stays lazy -- PEP 562's ``__getattr__`` below resolves it.
    from llmkit import __version__

__all__ = [
    "_DEFAULT_PROMPT",
    "_MEDIAN_QUANTILE",
    "_P10_QUANTILE",
    "_P90_QUANTILE",
    "_MAX_BENCH_WORKERS",
    "_PRICES_LOCK",
    "_aggregate",
    "_bare_model",
    "_fmt_stats",
    "_load_prompts",
    "_one_call",
    "_per_cell",
    "_percentile",
    "_pricing_of",
    "_print_human",
    "_raw_estimate",
    "_stats",
    "BenchOutcome",
    "BenchRecord",
    "exit_policy",
    "run_bench",
    "cmd_bench",
    "add_bench_parser",
    "EXIT_OK",
    "EXIT_PROVIDER_ERROR",
    "TokenEstimate",
    "bundled_scale",
    "estimate_tokens",
    "learned_scale",
    "LLMKitConfigurationError",
    "Message",
    "Role",
    "compute_cost",
    "__version__",
    "Iterator",
]


def __getattr__(name: str) -> Any:
    """PEP 562 lazy face: ``__version__`` resolves on first access
    (the module import stays I/O-free); anything else stays an
    AttributeError."""
    if name == "__version__":
        from llmkit import __version__ as _version

        return _version
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def cmd_bench(
    opts: BenchOptions,
    build_client: Callable[[ProviderOptions], Any],
    *,
    untracked_builder: Callable[[ProviderOptions], Any] | None = None,
) -> int:
    """CLI entry: build the client, run the bench. Errors route
    through cli_handle_error_debug like every other subcommand (the
    global --debug policy; consistent exit codes: provider errors 1,
    usage errors 2, internal 3).

    The worker factory rides ``untracked_builder`` (the owned face:
    the bench closes its worker clients with the pool itself); the
    factory is unused in the single-worker face, and a parallel run
    without the untracked builder refuses typed (the double-close
    face).
    """
    try:
        # The door check rides before the client build: a refusable
        # run never pays the provider handshake. Worker clients are
        # bench-owned -- they ride the untracked builder so the
        # process-exit stack never sees them (a stack entry the pool
        # would close again is the double-close face; worker-side
        # stack entries are the concurrent-entry race face); the
        # fallback is single-worker only.
        if untracked_builder is None and opts.parallel > 1:
            raise LLMKitConfigurationError(
                "bench --parallel > 1 needs an untracked_builder: "
                "worker clients are bench-owned and close with the "
                "pool, never as process-exit stack entries; the CLI "
                "passes cli_client.build_client_untracked")
        client = build_client(opts.config)
        factory = untracked_builder or build_client
        return run_bench(
            opts, client, client_factory=lambda: factory(opts.config)
        )
    except Exception as e:
        return cli_handle_error_debug(e, opts.debug)

def _positive_int(raw: str) -> int:
    """Type for ``--runs``/``--parallel``: non-positive values crash
    the harness downstream (a thread pool raises at 0 workers,
    aggregation divides by the run count), so the parse-time face is
    a clear usage error instead of a mid-run failure."""
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected an integer, got {raw!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def add_bench_parser(sub: Any, add_provider_flags: Any) -> None:
    """The bench subparser."""
    p = sub.add_parser(
        "bench",
        help="Benchmark model performance: latency, TTFT, tokens/sec, "
             "cost, cache impact.",
    )
    p.add_argument(
        "models", nargs="+", metavar="model",
        help="One or more 'provider/model' strings. Multiple models "
             "run the same tasks and are compared (model vs model, "
             "local vs cloud, one GPU vs another via two routes).",
    )
    p.add_argument(
        "--runs", type=_positive_int, default=5,
        help="Measured runs per (model, prompt) pair. Default 5.",
    )
    p.add_argument(
        "--stream", action="store_true",
        help="Measure streaming calls (reports TTFT). Default: "
             "non-streaming (total latency + throughput only).",
    )
    p.add_argument(
        "--parallel", type=_positive_int, default=1,
        help="Concurrent in-flight calls per model (a full ring of "
             "models runs concurrently; the worker pool caps at 32 and "
             "a wider ring queues within the bound). Default 1: "
             "single-flight measures the model; parallel measures "
             "client-side contention -- different numbers, choose "
             "deliberately.",
    )
    p.add_argument(
        "--prompt", default=None,
        help="One inline prompt.",
    )
    p.add_argument(
        "--prompt-file", default=None,
        help="A file that IS one prompt, entire contents, exactly as "
             "a caller would send it.",
    )
    p.add_argument(
        "--prompt-dir", default=None,
        help="A directory of prompts: one prompt PER FILE, file by "
             "file (.txt/.md).",
    )
    p.add_argument(
        "--json", action="store_true",
        help="Full JSON record (every run's raw numbers, aggregates, "
             "estimate/actual pairs -- the estimator calibration row).",
    )
    p.add_argument(
        "--no-warmup", action="store_true",
        help="Include the first call in stats (measure cold start).",
    )
    p.add_argument(
        "--seed", type=int, default=None,
        help="Sampling seed, passed through where the provider "
             "supports it.",
    )
    add_provider_flags(p, include_model=False)