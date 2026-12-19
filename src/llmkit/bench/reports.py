"""The bench record-reporting stage.

The typed record core (BenchOutcome, the frozen BenchRecord, the
exit policy), the quantile stats family, aggregation over cells
and models, and the terminal report faces.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from enum import Enum
from typing import Any

from llmkit.cli_helpers.cli_call import EXIT_OK, EXIT_PROVIDER_ERROR
from llmkit.pricing import compute_cost

from .pricing import _pricing_of


# The three reported quantiles: median plus the p10/p90 spread
# (_stats' output keys map 1:1 onto these). Named once so the set
# is a known set, not three scattered literals.
_MEDIAN_QUANTILE = 0.50
_P10_QUANTILE = 0.10
_P90_QUANTILE = 0.90


# -- the typed bench core ----------------------------------
#
# BenchOutcome is a str-enum so the report shape is unchanged
# ("answered"/"error" serialize and compare exactly as the old
# string literals did). BenchRecord is frozen because a record is
# a measurement: nothing downstream may quietly edit a cell, and
# the warmup/prompt_index stamps go through dataclasses.replace --
# a conscious copy, never an in-place mutation. The error field
# carries the exception class name only (the report stays data,
# not tracebacks).

class BenchOutcome(str, Enum):
    ANSWERED = "answered"
    ERROR = "error"


@dataclass(frozen=True)
class BenchRecord:
    """One measured call. prompt_index is None on warmup records
    (they belong to no measured cell)."""

    model: str
    prompt_chars: int
    estimated_prompt_tokens: int
    estimate_confidence: str
    outcome: BenchOutcome
    error: str | None
    latency_s: float | None
    ttft_s: float | None
    usage: dict[str, Any] | None
    cost_usd: float | None
    warmup: bool = False
    prompt_index: int | None = None


def exit_policy(records: list[BenchRecord]) -> int:
    """The exit policy: 0 when every call answered,
    EXIT_PROVIDER_ERROR when any cell failed. Failures stay data in
    the report; CI reads the exit code."""
    failed = sum(1 for r in records if r.outcome is BenchOutcome.ERROR)
    if failed:
        print(
            f"bench: {failed} of {len(records)} call(s) failed "
            "(outcome=error in the report)",
            file=sys.stderr,
        )
        return EXIT_PROVIDER_ERROR
    return EXIT_OK


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation percentile over a SORTED list."""
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    idx = q * (len(sorted_values) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_values[lo]
    frac = idx - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def _stats(values: list[float]) -> dict[str, float | None]:
    """Median + p10/p90 + mean; the spread is the truth."""
    if not values:
        return {"median": None, "p10": None, "p90": None, "mean": None}
    ordered = sorted(values)
    return {
        "median": _percentile(ordered, _MEDIAN_QUANTILE),
        "p10": _percentile(ordered, _P10_QUANTILE),
        "p90": _percentile(ordered, _P90_QUANTILE),
        "mean": sum(ordered) / len(ordered),
    }


def _aggregate(cells: list[BenchRecord], client: Any = None, prices: dict[str, Any] | None = None) -> dict[str, Any]:
    """Per (model, prompt) or per-model aggregation: quantiles for
    latencies and throughput; sums for cost/cache; failure counts.

    Unpriced calls: a call that reported usage but found no
    pricing row counts as unpriced -- a SILENT provider (usage=None)
    does not. cost stays the honest sum of what was actually
    priced, never a guessed zero."""
    answered = [r for r in cells if r.outcome is BenchOutcome.ANSWERED]
    lat = [r.latency_s for r in answered if r.latency_s is not None]
    ttft = [r.ttft_s for r in answered if r.ttft_s is not None]

    # Throughput: output tokens / whole-call wall time: the window
    # includes prompt processing and queueing, so this is an
    # end-to-end tokens-per-second, NOT generation-only
    # speed -- the key name now says so. A generation-only rate would
    # subtract ttft on stream cells.)
    tput: list[float] = []
    for r in answered:
        u = r.usage or {}
        out_t = u.get("output_tokens") or 0
        # Zero-latency cells (a perf_counter-floor wall clock) are
        # excluded from the rate list: _stats interpolates quantiles,
        # so a single inf entry poisons every p10/p90 row of the
        # report.
        if r.latency_s is not None and r.latency_s > 0:
            tput.append(out_t / r.latency_s)

    unpriced = sum(
        1 for r in answered
        if r.usage is not None and r.cost_usd is None
    )
    cost = sum(r.cost_usd or 0.0 for r in answered)
    in_t = sum((r.usage or {}).get("input_tokens") or 0 for r in answered)
    out_t = sum((r.usage or {}).get("output_tokens") or 0 for r in answered)
    cached = sum(
        (r.usage or {}).get("cached_input_tokens") or 0
        for r in answered
    )
    cache_reported = any(
        (r.usage or {}).get("cached_input_tokens") is not None
        for r in answered
    )
    # Effective cost with cache discounts is what compute_cost
    # already returns (it bills the cached bucket at the entry's
    # cache rate); the naive cost recomputes at full input rate.
    # compute_cost returns per-call USD, so the memoized rates are
    # USD per token and the naive cost is a plain tokens x rate sum.
    naive_cost = 0.0
    # The rates memo keys on the FULL id: the pricing row is
    # provider-specific, and bare ids collide across providers
    # (two providers can both expose the same bare id with
    # different price ladders).
    rates: dict[str, tuple[float | None, float | None]] = {}
    for r in answered:
        u = r.usage or {}
        if r.model not in rates:
            try:
                _prices = _pricing_of(client, r.model, prices)
                rates[r.model] = (
                    compute_cost(_prices, {"input_tokens": 1, "output_tokens": 0}),
                    compute_cost(_prices, {"input_tokens": 0, "output_tokens": 1}),
                )
            except Exception:
                # An unresolvable or unpriceable row skips only its
                # model's naive-cost contribution; the report's other
                # sums never crash on the pricing face.
                rates[r.model] = (None, None)
        in_rate, out_rate = rates[r.model]
        if in_rate is None or out_rate is None:
            continue
        naive_cost += (
            (u.get("input_tokens") or 0) * in_rate
            + (u.get("output_tokens") or 0) * out_rate
        )

    # Estimates and actuals are summed over the same (answered) runs; a failed
    # run has an estimate but no actual and would skew the ratio down.
    est_sum = sum(r.estimated_prompt_tokens for r in answered)
    act_sum = sum(
        (r.usage or {}).get("input_tokens") or 0
        for r in answered
    )
    return {
        "runs": len(cells),
        "failures": len(cells) - len(answered),
        "latency_s": _stats(lat),
        "ttft_s": _stats(ttft) if ttft else None,
        "end_to_end_tokens_per_s": _stats(tput),
        "prompt_tokens": in_t,
        "output_tokens": out_t,
        "cached_input_tokens": cached if cache_reported else None,
        "cache_hit_ratio": (
            round(cached / in_t, 4) if cache_reported and in_t else None
        ),
        "cost_usd": round(cost, 6),
        "unpriced_calls": unpriced,
        # None = no pricing row behind the attempts (the witness is
        # the rates memo: every pair unresolved); a computed 0.0 is a
        # legitimate zero (complete free ladders, zero-token calls)
        # and rides. A partially-priced set computes a partial sum:
        # unpriced calls are skipped in the naive recomputation and
        # counted in unpriced_calls, so the value is the priced
        # calls' cost, never a whole-set claim.
        "naive_cost_usd": (
            round(naive_cost, 6)
            if any(
                in_rate is not None or out_rate is not None
                for in_rate, out_rate in rates.values()
            ) else None
        ),
        # The calibration row: sum(actual)/sum(estimate).
        "implied_density_scale": (
            round(act_sum / est_sum, 4) if est_sum and act_sum else None
        ),
    }


def _per_cell(
    records: list[BenchRecord],
) -> dict[tuple[str, int], list[BenchRecord]]:
    """Group measured records by (model, prompt_index) cell.

    The completeness face is an explicit guard, not an assert: under
    ``python -O`` asserts vanish and an unindexed record would
    silently key the cell report as (model, None) and pollute the
    calibration rollup. Only warmup records are unindexed (they live
    in warmup_records), so a measured record without a prompt_index
    is a scheduler bug -- refuse loud.
    """
    per_cell: dict[tuple[str, int], list[BenchRecord]] = {}
    for r in records:
        if r.prompt_index is None:
            # A scheduler bug is a library-internal failure, not the
            # caller's input: the RuntimeError spelling keeps it off
            # the (ValueError, TypeError) USAGE bucket, so the CLI's
            # final fallback maps it to the internal-error exit code.
            raise RuntimeError(
                "bench aggregation: measured record has no prompt_index "
                f"(model={r.model!r}, outcome={r.outcome.value})")
        per_cell.setdefault((r.model, r.prompt_index), []).append(r)
    return per_cell


def _fmt_stats(st: dict[str, Any] | None, unit: str = "s") -> str:
    if not st or st.get("median") is None:
        return "-"
    med = st["median"]
    p10 = st.get("p10")
    p90 = st.get("p90")
    if p10 is None or p90 is None:
        return f"{med:.3f}{unit}"
    return f"{med:.3f}{unit} [{p10:.3f}-{p90:.3f}]"


def _print_human(report: dict[str, Any]) -> None:
    """The terminal table: one row per (model, prompt) cell, then the
    per-model rollup."""
    out = sys.stdout
    print("llmkit bench", file=out)
    cfg = report["config"]
    print(
        f"  models: {', '.join(cfg['models'])}  runs: {cfg['runs']}  "
        f"parallel: {cfg['parallel']}  workers: {cfg['effective_parallel']}  "
        f"stream: {cfg['stream']}  "
        f"warmup: {cfg['warmup']}",
        file=out,
    )
    for h in report["prompt_estimates"]:
        print(
            f"  prompt {h['prompt_index']}: {h['chars']} chars, "
            f"~{h['estimated_tokens']} tokens (estimated, "
            f"{h['estimate_confidence']} tier)",
            file=out,
        )
    print(file=out)

    hdr = (
        f"  {'model':32s} {'prompt':>6s} {'latency':>22s} "
        f"{'tokens/s':>16s} {'ttft':>16s} {'fail':>4s} "
        f"{'cost':>10s} {'cache':>8s}"
    )
    print(hdr, file=out)
    for key, agg in report["cells"].items():
        # rsplit: the prompt index is the LAST separator in the built
        # key, so a model id carrying a literal "|" keeps its name.
        model, prompt_index = key.rsplit("|", 1)
        cache = agg["cache_hit_ratio"]
        cache_s = f"{cache:.0%}" if cache is not None else "-"
        answered = agg["runs"] - agg["failures"]
        fully_unpriced = answered > 0 and agg["unpriced_calls"] == answered
        cost_s = "-" if fully_unpriced else f"{agg['cost_usd']:>10.4f}"
        print(
            f"  {model[:32]:32s} {prompt_index:>6s} "
            f"{_fmt_stats(agg['latency_s']):>22s} "
            f"{_fmt_stats(agg['end_to_end_tokens_per_s'], ''):>16s} "
            f"{_fmt_stats(agg['ttft_s']):>16s} "
            f"{agg['failures']:>4d} "
            f"{cost_s:>10s} "
            f"{cache_s:>8s}",
            file=out,
        )
    print(file=out)
    print("  per-model rollup:", file=out)
    for model, agg in report["models"].items():
        cache = agg["cache_hit_ratio"]
        cache_s = f"{cache:.0%}" if cache is not None else "-"
        scale = agg["implied_density_scale"]
        scale_s = f"{scale:.2f}" if scale is not None else "-"
        answered = agg["runs"] - agg["failures"]
        fully_unpriced = answered > 0 and agg["unpriced_calls"] == answered
        cost_s = "-" if fully_unpriced else f"${agg['cost_usd']:.4f}"
        print(
            f"  {model[:32]:32s} "
            f"{_fmt_stats(agg['latency_s']):>22s} "
            f"{_fmt_stats(agg['end_to_end_tokens_per_s'], ''):>16s} "
            f"{agg['failures']:>4d} failures  "
            f"{cost_s}  "
            f"cache {cache_s}  "
            f"implied density_scale {scale_s}",
            file=out,
        )
