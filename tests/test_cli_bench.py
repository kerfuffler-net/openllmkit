"""The bench subcommand (spec 285): scheduler, aggregation, and
source-resolution tests over the mock provider.

The live smoke test (quark endpoint) proved the real
path end to end: glm-5.2:cloud vs qwen3.8:27b, cache 98% vs '-',
implied density_scale per model. These tests pin the MECHANICS
with the mock provider: prompt sources (the ruled simple rule),
round-robin interleave order, warmup exclusion, failure results,
quantile aggregation, and the JSON record's estimate/actual pairs.
"""

from __future__ import annotations

import json

import pytest

from llmkit.errors import LLMKitConfigurationError
from llmkit.cli_helpers.cli_call import (
    EXIT_INTERNAL_ERROR,
    EXIT_PROVIDER_ERROR,
    EXIT_USAGE_ERROR,
)
from llmkit.model_info import ModelPricing
from llmkit.cli_bench import (
    _aggregate,
    _load_prompts,
    _stats,
    cmd_bench,
    run_bench,
)


# --- Prompt sources (the ruled simple rule) ------------------------------


def _args(**kw):
    base = {
        "models": ["mock/helmsman"],
        "prompt": None,
        "prompt_file": None,
        "prompt_dir": None,
        "runs": 1,
        "stream": False,
        "parallel": 1,
        "json": False,
        "no_warmup": True,
        "seed": None,
    }
    base.update(kw)
    from llmkit.cli_options import BenchOptions
    return BenchOptions(**base)


def test_default_prompt_when_no_source(tmp_path):
    prompts = _load_prompts(_args())
    assert len(prompts) == 1
    assert "streaming" in prompts[0].lower()


def test_prompt_file_is_entire_content(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text("Line one\n\nLine two\nLine three")
    prompts = _load_prompts(_args(prompt_file=str(f)))
    # THE ENTIRE FILE IS ONE PROMPT -- blank lines included, no
    # splitting (the simple rule).
    assert prompts == ["Line one\n\nLine two\nLine three"]


def test_prompt_dir_one_per_file(tmp_path):
    (tmp_path / "a.txt").write_text("prompt a")
    (tmp_path / "b.md").write_text("prompt b")
    (tmp_path / "ignore.bin").write_bytes(b"nope")
    prompts = _load_prompts(_args(prompt_dir=str(tmp_path)))
    # One prompt PER FILE, file by file (sorted), .txt/.md only.
    assert prompts == ["prompt a", "prompt b"]


def test_missing_prompt_file_fails_loud(tmp_path):
    with pytest.raises(LLMKitConfigurationError, match="not found"):
        _load_prompts(_args(prompt_file=str(tmp_path / "nope.txt")))


def test_empty_prompt_dir_fails_loud(tmp_path):
    with pytest.raises(LLMKitConfigurationError, match="no .txt/.md"):
        _load_prompts(_args(prompt_dir=str(tmp_path)))


# --- Aggregation mechanics -----------------------------------------------


def test_stats_median_and_quantiles():
    st = _stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert st["median"] == 3.0
    assert st["p10"] < st["p90"]
    assert st["mean"] == 3.0


def test_stats_empty_is_none():
    st = _stats([])
    assert st["median"] is None


def _record(**kw):
    base = {
        "model": "mock/helmsman",
        "prompt_chars": 10,
        "estimated_prompt_tokens": 100,
        "estimate_confidence": "universal",
        "outcome": "answered",
        "error": None,
        "latency_s": 1.0,
        "ttft_s": None,
        "usage": {"input_tokens": 120, "output_tokens": 50},
        "cost_usd": 0.001,
        "prompt_index": 0,
        "warmup": False,
    }
    base.update(kw)
    from llmkit.cli_bench import BenchOutcome, BenchRecord
    base["outcome"] = BenchOutcome(base["outcome"])
    return BenchRecord(**base)


def test_aggregate_failure_counts():
    agg = _aggregate([
        _record(),
        _record(outcome="error", error="LLMKitAuthError", usage=None, cost_usd=None),
    ])
    assert agg["runs"] == 2
    assert agg["failures"] == 1
    # Failure runs contribute NO tokens (their usage is None).
    assert agg["prompt_tokens"] == 120


def test_aggregate_cache_ratio_and_calibration_row():
    agg = _aggregate([
        _record(usage={"input_tokens": 200, "output_tokens": 10,
                       "cached_input_tokens": 150}),
        _record(usage={"input_tokens": 200, "output_tokens": 10,
                       "cached_input_tokens": 100}),
    ])
    assert agg["cached_input_tokens"] == 250
    assert agg["cache_hit_ratio"] == 0.625
    # The calibration row: sum(actual) / sum(estimate) = 400/200.
    assert agg["implied_density_scale"] == 2.0


def test_aggregate_cache_absent_is_none():
    # Local Ollama: no cache field at all -> None, never guessed zero.
    agg = _aggregate([_record(usage={"input_tokens": 50, "output_tokens": 5})])
    assert agg["cached_input_tokens"] is None
    assert agg["cache_hit_ratio"] is None


def test_aggregate_ttft_only_from_streaming_runs():
    agg = _aggregate([_record(ttft_s=0.5)])
    assert agg["ttft_s"] is not None
    agg = _aggregate([_record(ttft_s=None)])
    assert agg["ttft_s"] is None


def test_measured_record_without_index_refuses():
    """A measured record without a prompt_index refuses loud -- an
    explicit runtime-error guard, not an assert: under `python -O`
    asserts vanish and the cell report would silently key (model,
    None). The scheduler bug is a library-internal failure (its
    RuntimeError spelling maps to the internal exit bucket), not
    caller input.
    """
    from llmkit.cli_bench import _per_cell

    rec = _record(prompt_index=None)
    with pytest.raises(RuntimeError, match="no prompt_index"):
        _per_cell([rec])


def test_naive_cost_is_flat_rate_usd():
    """The naive cost is a plain tokens x rate sum at per-call USD
    rates -- no per-million rescale dance; the cliff-adjusted
    cost_usd sum stays a separate figure."""
    from types import SimpleNamespace

    class _FlatRates:
        # _pricing_of reads .pricing off the resolved ModelInfo row.
        def resolve_model_info(self, model, provider):
            return SimpleNamespace(pricing=ModelPricing(
                input_per_million=2.0, output_per_million=6.0))

    agg = _aggregate(
        [_record(usage={"input_tokens": 120, "output_tokens": 50})],
        client=_FlatRates(),
    )
    # 120 x $2/M + 50 x $6/M = $0.00054 exactly.
    assert agg["naive_cost_usd"] == 0.00054


def test_bench_binary_prompt_file_maps_config_error(tmp_path):
    # A binary --prompt-file rides the same typed "cannot be read"
    # configuration error as an unreadable one (no traceback face).
    from llmkit.cli_bench import _load_prompts
    from llmkit.errors import LLMKitConfigurationError
    from llmkit.cli_options import options_for
    from llmkit.cli_parser import build_parser

    p = tmp_path / "blob.bin"
    p.write_bytes(b"\xff\xfe not utf-8")
    opts = options_for(build_parser().parse_args(
        ["bench", "mock/helmsman", "--prompt-file", str(p)]))
    with pytest.raises(LLMKitConfigurationError, match="cannot be read"):
        _load_prompts(opts)


# --- End-to-end over the mock provider ------------------------------------


def _mock_client():
    from llmkit import ClientConfig, LLMClient
    return LLMClient(ClientConfig(
        default_provider="mock", default_model="mock/helmsman",
    ))


def test_bench_json_record_shape(capsys):
    client = _mock_client()
    args = _args(models=["mock/helmsman"], runs=2, json=True)
    rc = run_bench(args, client)
    assert rc == 0
    out = capsys.readouterr().out
    report = json.loads(out)
    # Config echoed.
    assert report["config"]["runs"] == 2
    assert report["config"]["models"] == ["mock/helmsman"]
    # Estimate/actual pairs per run (the calibration row ruling).
    records = report["records"]
    assert len(records) == 2
    for r in records:
        assert r["estimated_prompt_tokens"] > 0
        assert r["usage"]["input_tokens"] > 0
    agg = report["models"]["mock/helmsman"]
    assert agg["implied_density_scale"] is not None
    # Warmup records excluded from stats (no_warmup=True here ->
    # the warmup list is empty).
    assert report["warmup_records"] == []


def test_bench_warmup_excluded_from_stats(capsys):
    client = _mock_client()
    args = _args(models=["mock/helmsman"], runs=1, json=True, no_warmup=False)
    rc = run_bench(args, client)
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    # One warmup call fired (per model-prompt), recorded separately,
    # excluded from the measured aggregates.
    assert len(report["warmup_records"]) == 1
    assert report["warmup_records"][0]["warmup"] is True
    assert report["config"]["runs"] == 1
    assert len(report["records"]) == 1


def test_bench_warmup_failure_ignored_by_exit_code(capsys):
    """A failed warmup stays data in the report but does not move
    the exit code: the exit policy reads the measured runs only."""
    client = _mock_client()
    client.get_provider("mock").fail_next_n(RuntimeError("warmup boom"), 1)
    args = _args(models=["mock/helmsman"], runs=1, json=True, no_warmup=False)
    rc = run_bench(args, client)
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["warmup_records"]) == 1
    assert len(report["records"]) == 1


def test_bench_human_table_renders(capsys):
    client = _mock_client()
    args = _args(models=["mock/helmsman"], runs=1)
    rc = run_bench(args, client)
    assert rc == 0
    out = capsys.readouterr().out
    assert "llmkit bench" in out
    assert "tokens/s" in out
    assert "per-model rollup" in out
    assert "implied density_scale" in out
    # The header carries the calibration tier (spec 285's example).
    assert "(estimated, " in out and "tier)" in out


def test_bench_parser_registered():
    from llmkit.cli_parser import build_parser
    parser = build_parser()
    # The subcommand exists and parses its model list.
    ns = parser.parse_args([
        "bench", "mock/helmsman", "mock/compass",
        "--runs", "3", "--stream", "--json",
    ])
    assert ns.models == ["mock/helmsman", "mock/compass"]
    assert ns.runs == 3
    assert ns.stream is True
    assert ns.json is True

def test_aggregate_rates_memo_keys_the_full_model_id():
    from types import SimpleNamespace

    class _C:
        """Two providers exposing the SAME bare id with different
        ladders: the pricing row is provider-specific, so the memo
        must not collapse them."""

        def __init__(self, prices):
            self._prices = prices

        def resolve_model_info(self, bare, prov=None):
            assert bare == "helmsman"
            return SimpleNamespace(pricing=self._prices.get(prov))

    prices = {
        "alpha": ModelPricing(input_per_million=5.0, output_per_million=1.0),
        "beta": ModelPricing(input_per_million=50.0, output_per_million=1.0),
    }
    agg = _aggregate([
        _record(model="alpha/helmsman", cost_usd=None,
                usage={"input_tokens": 1_000_000, "output_tokens": 0}),
        _record(model="beta/helmsman", cost_usd=None,
                usage={"input_tokens": 1_000_000, "output_tokens": 0}),
    ], client=_C(prices))
    # alpha: 1M * 5.0/M = 5.0; beta: 1M * 50.0/M = 50.0. A memo keyed
    # on the bare id bills beta at alpha's rates and sums to 10.0.
    assert agg["naive_cost_usd"] == 55.0


def test_naive_cost_zero_rides_and_none_means_no_pricing():
    """A complete free ladder computes a REAL zero -- it rides as
    0.0; a model with no pricing row stays None (the naive-cost row
    distinguishes "not computable" from "computed to zero")."""
    from types import SimpleNamespace

    class _C:
        def __init__(self, row):
            self._row = row

        def resolve_model_info(self, bare, prov=None):
            assert bare == "helmsman"
            return SimpleNamespace(pricing=self._row)

    zero = _aggregate([
        _record(model="alpha/helmsman", cost_usd=None,
                usage={"input_tokens": 10, "output_tokens": 0}),
    ], client=_C(ModelPricing(input_per_million=0.0, output_per_million=0.0)))
    assert zero["naive_cost_usd"] == 0.0

    unpriced = _aggregate([
        _record(model="alpha/helmsman", cost_usd=None,
                usage={"input_tokens": 10, "output_tokens": 0}),
    ], client=_C(None))
    assert unpriced["naive_cost_usd"] is None


def test_naive_cost_partial_pricing_reports_priced_subset():
    """A partially-priced set computes a PARTIAL naive cost: the
    priced call's rate rides, the unpriced call skips the sum and
    is disclosed in unpriced_calls. None stays reserved for the
    no-pricing-at-all face (a witness pair exists here)."""
    from types import SimpleNamespace

    class _S:
        # _pricing_of hands the resolver the SPLIT face: bare id +
        # provider (the existing _C doubles assert bare == "helmsman").
        def resolve_model_info(self, bare, prov=None):
            return SimpleNamespace(
                pricing=ModelPricing(input_per_million=1.0,
                                     output_per_million=0.0)
                if prov == "priced" else None)

    mixed = _aggregate([
        _record(model="priced/m", cost_usd=1.234,
                usage={"input_tokens": 1_000_000, "output_tokens": 0}),
        _record(model="unpriced/m", cost_usd=None,
                usage={"input_tokens": 2_000_000, "output_tokens": 0}),
    ], client=_S())
    assert mixed["naive_cost_usd"] == 1.0  # the priced call's rate
    assert mixed["unpriced_calls"] == 1    # the unpriced call, disclosed


# --- The CLI-error door (the shared mapping, not a bespoke body) ----------


def test_cmd_bench_provider_error_exits_provider_not_usage(capsys):
    """A provider error at the build boundary rides
    cli_handle_error_debug like every other subcommand: the door's
    friendly stderr face and EXIT_PROVIDER_ERROR, not the old bench
    body's bespoke usage-code mapping."""
    from llmkit.errors import LLMKitProviderError

    def _boom(cfg):
        raise LLMKitProviderError("mock", None, "upstream down")

    rc = cmd_bench(_args(), _boom)
    out = capsys.readouterr()
    assert rc == EXIT_PROVIDER_ERROR
    # The door's friendly face: provider + message (print_error),
    # not the old bespoke bench body's format.
    assert "Error: [mock]" in out.err


def test_cmd_bench_unexpected_error_uses_the_mapped_bucket(capsys):
    """A non-provider failure rides the same door: the shared type
    table gives RuntimeError the internal bucket (no traceback, no
    bespoke mapping)."""

    def _kaboom(cfg):
        raise RuntimeError("kaboom")

    rc = cmd_bench(_args(), _kaboom)
    out = capsys.readouterr()
    assert rc == EXIT_INTERNAL_ERROR
    assert "RuntimeError" in out.err


def test_cmd_bench_parallel_without_untracked_builder_refuses(capsys):
    # A parallel run whose worker clients ride the tracked builder is
    # the process-exit double-close face: the door refuses typed
    # (the usage bucket). The CLI passes the untracked builder, so
    # production never rides this face.
    def _builder(cfg):
        return _mock_client()

    rc = cmd_bench(_args(parallel=2), _builder)
    out = capsys.readouterr()
    assert rc == EXIT_USAGE_ERROR
    assert "untracked_builder" in out.err


def test_cmd_bench_parallel_with_untracked_builder_runs(capsys):
    # The production wiring (cli.py passes build_client_untracked):
    # a parallel run with the untracked builder present runs clean --
    # the door refusal owns only its absent face.
    def _builder(cfg):
        return _mock_client()

    rc = cmd_bench(
        _args(models=["mock/helmsman"], runs=1, parallel=2), _builder,
        untracked_builder=_builder)
    assert rc == 0


def test_bench_huge_parallel_clamps_to_bounded_pool(capsys, monkeypatch):
    """A wide --parallel x model list still runs: the pool clamps to
    a bounded worker count instead of spawning ring-size threads."""
    import llmkit.bench.runs as bench_runs_mod

    real_executor = bench_runs_mod.ThreadPoolExecutor
    seen_workers = []

    class _RecordingPool:
        def __new__(cls, *a, **kw):
            seen_workers.append(kw.get("max_workers"))
            return real_executor(*a, **kw)

    monkeypatch.setattr(bench_runs_mod, "ThreadPoolExecutor", _RecordingPool)
    args = _args(models=["mock/helmsman", "mock/helmsman"], runs=1, parallel=50, json=True)
    rc = run_bench(args, _mock_client(), client_factory=_mock_client)
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["records"]) == 2
    assert report["config"]["effective_parallel"] == 16
    assert seen_workers
    assert all(w is not None and w <= 32 for w in seen_workers)
