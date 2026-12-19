"""The CLI-hygiene batch.

M78 -- bench typing. One typed core: a frozen BenchRecord
dataclass, a BenchOutcome enum, ONE exit-policy function (clean
exits 0; all-failed and partial report and exit nonzero). Worker
exceptions become results (the error class lands in the record,
never a raw traceback). compute_cost's R5 discipline is adopted:
unpriced calls (usage reported, no pricing row) count; cost stays
honest None. The throughput metric is renamed end-to-end
(``end_to_end_tokens_per_s``): the measurement window is the
whole call -- the old ``tokens_per_s`` name claimed a
generation-only rate its own comment denied.

M82 -- argparse decoupling. The parser layer constructs typed
per-command dataclasses (``llmkit.cli_options``); argparse
Namespace never crosses the parser boundary (cli.py /
cli_options.py / cli_parser.py only); handlers and helpers take
plain options objects; the getattr fallbacks that hid missing
config die below the boundary. Slash handlers take (state,
rest) -- the dead args param goes.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llmkit.cli_bench import (
    BenchOutcome,
    BenchRecord,
    _aggregate,
    _one_call,
    exit_policy,
    run_bench,
)
from llmkit.cli_options import (
    BenchOptions,
    ChatOptions,
    CompleteOptions,
    ProviderOptions,
    options_for,
)


# -- M78: the typed bench core -------------------------------------------

def _rec(
    outcome: BenchOutcome,
    *,
    usage: dict[str, Any] | None = None,
    cost_usd: float | None = None,
    latency_s: float | None = 0.5,
    model: str = "mock/a",
    estimated_prompt_tokens: int = 1,
    ttft_s: float | None = None,
) -> BenchRecord:
    return BenchRecord(
        model=model,
        prompt_chars=2,
        estimated_prompt_tokens=estimated_prompt_tokens,
        estimate_confidence="model",
        outcome=outcome,
        error=None,
        latency_s=latency_s,
        ttft_s=ttft_s,
        usage=usage,
        cost_usd=cost_usd,
        warmup=False,
        prompt_index=0,
    )


def test_the_record_is_frozen_and_typed() -> None:
    r = _rec(BenchOutcome.ANSWERED)
    assert r.outcome is BenchOutcome.ANSWERED
    assert r.cost_usd is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.model = "x"  # type: ignore[misc]


def test_the_outcome_enum_is_answered_and_error() -> None:
    assert {m.name for m in BenchOutcome} == {"ANSWERED", "ERROR"}


def test_one_exit_policy_function() -> None:
    clean = [_rec(BenchOutcome.ANSWERED)]
    partial = [_rec(BenchOutcome.ANSWERED), _rec(BenchOutcome.ERROR)]
    all_failed = [_rec(BenchOutcome.ERROR), _rec(BenchOutcome.ERROR)]
    assert exit_policy(clean) == 0
    assert exit_policy(partial) == 1
    assert exit_policy(all_failed) == 1


def test_worker_exceptions_are_results_not_tracebacks() -> None:
    class _Boom:
        def complete(
            self, messages: Any, model: str | None = None, seed: int | None = None
        ) -> Any:
            raise RuntimeError("worker blew up")

    r = _one_call(_Boom(), "mock/a", "hi", stream=False, seed=None)
    assert r.outcome is BenchOutcome.ERROR
    assert r.error == "RuntimeError"
    assert r.latency_s is not None


def test_records_serialize_to_the_report_shape() -> None:
    d = dataclasses.asdict(_rec(BenchOutcome.ANSWERED, usage={"input_tokens": 1}))
    assert d["outcome"] == "answered"  # str-enum: JSON-able, report shape kept
    assert "answered" in json.dumps(d)


def test_unpriced_calls_count_cost_stays_none() -> None:
    # R5 discipline: usage reported but no pricing row -> the call
    # counts as unpriced; a silent provider (usage=None) does NOT.
    unpriced = _rec(
        BenchOutcome.ANSWERED,
        usage={"input_tokens": 3, "output_tokens": 2},
        cost_usd=None,
    )
    silent = _rec(BenchOutcome.ANSWERED, usage=None, cost_usd=None)
    agg = _aggregate([unpriced, silent])
    assert agg["unpriced_calls"] == 1
    assert agg["cost_usd"] == 0.0  # honest: nothing was priced


def test_throughput_is_renamed_end_to_end() -> None:
    r = _rec(
        BenchOutcome.ANSWERED,
        usage={"input_tokens": 1, "output_tokens": 4},
        cost_usd=None,
        latency_s=0.5,
    )
    agg = _aggregate([r])
    assert "tokens_per_s" not in agg
    tput = agg["end_to_end_tokens_per_s"]
    assert tput is not None and tput["median"] == pytest.approx(8.0)


# -- M82: the typed options layer -----------------------------------------

def test_the_options_layer_is_complete() -> None:
    import llmkit.cli_options as co

    for name in (
        "ProviderOptions",
        "CompleteOptions",
        "ChatOptions",
        "EmbedOptions",
        "EmbedImagesOptions",
        "EstimateOptions",
        "TranscribeOptions",
        "ModelsOptions",
        "BenchOptions",
        "options_for",
    ):
        assert hasattr(co, name), name
    assert dataclasses.is_dataclass(co.CompleteOptions)


def _ns(**kw: Any) -> argparse.Namespace:
    return argparse.Namespace(**kw)


_PROVIDER_FLAGS_NONE = {
    "ollama_base_url": None,
    "anthropic_base_url": None,
    "openai_base_url": None,
    "openai_organization": None,
    "gemini_base_url": None,
    "vllm_base_url": None,
    "stream_timeout": None,
}


def test_options_for_constructs_per_command() -> None:
    complete_ns = _ns(
        command="complete", prompt="hi", images=[], system=None,
        system_file=None, temperature=None, max_tokens=None,
        format_schema=None, seed=None, retries=None, show_usage=False,
        show_timing=False, json=False, stream=False, debug=False,
        model=None, **_PROVIDER_FLAGS_NONE,
    )
    opts = options_for(complete_ns)
    assert isinstance(opts, CompleteOptions)
    assert opts.prompt == "hi"

    bench_ns = _ns(
        command="bench", models=["mock/a"], runs=1, stream=False,
        parallel=1, prompt=None, prompt_file=None, prompt_dir=None,
        json=False, no_warmup=True, seed=None, debug=False,
        **_PROVIDER_FLAGS_NONE,
    )
    bopts = options_for(bench_ns)
    assert isinstance(bopts, BenchOptions)
    assert bopts.models == ["mock/a"] and bopts.no_warmup is True

    assert options_for(_ns(command="version")) is None
    assert options_for(_ns(command="providers")) is None


def test_namespace_never_crosses_the_parser_boundary() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "llmkit"
    files = [root / "cli_bench.py", root / "cli_client.py", root / "cli_state.py"]
    for sub in ("cli_commands", "cli_helpers", "cli_slash"):
        files.extend(sorted((root / sub).glob("*.py")))
    for p in files:
        src = p.read_text()
        assert "argparse.Namespace" not in src, (
            f"{p.name}: Namespace below the parser boundary"
        )
        assert "getattr(args" not in src, (
            f"{p.name}: getattr(args...) fallback below the boundary"
        )
    # The conversion home is real: cli_options is where Namespace
    # arrives and dies.
    assert "argparse.Namespace" in (root / "cli_options.py").read_text()


def test_helpers_take_plain_objects() -> None:
    from llmkit.cli_helpers.complete import load_complete_images
    from llmkit.cli_helpers.repl import load_chat_system

    copts = CompleteOptions(
        config=ProviderOptions(), prompt="hi", images=[], system=None,
        system_file=None, temperature=None, max_tokens=None,
        format_schema=None, seed=None, retries=None, stream=False,
        show_usage=False, show_timing=False, json=False, debug=False,
    )
    blocks, _err = load_complete_images(copts)
    assert blocks == []
    assert _err is None

    hopts = ChatOptions(
        config=ProviderOptions(), system="hello", system_file=None,
        image=[], temperature=None, max_tokens=None, format_schema=None,
        retries=None, stream=False, show_usage=False, show_timing=False,
        debug=False,
    )
    assert load_chat_system(hopts) == "hello"


def test_client_resolvers_take_provider_options() -> None:
    src = (Path(__file__).resolve().parents[1] / "src/llmkit/cli_client.py").read_text()
    assert "args: argparse.Namespace" not in src
    assert src.count("opts: ProviderOptions") >= 3
    from llmkit import cli_client

    assert cli_client.resolve_model(
        ProviderOptions(model="mock/helmsman"), capability="complete"
    ) == "mock/helmsman"
    assert cli_client.resolve_model(
        ProviderOptions(embed_model="mock/compass"), capability="embed"
    ) == "mock/compass"


def test_slash_handlers_take_state_only() -> None:
    from llmkit.cli_slash import handle_slash_command

    params = list(inspect.signature(handle_slash_command).parameters)
    assert params == ["line", "state"]


def test_run_bench_takes_options_end_to_end() -> None:
    class _Ok:
        def complete(
            self, messages: Any, model: str | None = None, seed: int | None = None
        ) -> Any:
            return SimpleNamespace(usage={"input_tokens": 3, "output_tokens": 2})

        def resolve_model_info(self, model_id: str, provider: str | None = None) -> Any:
            return None  # no row: the call is unpriced, not failed

    opts = BenchOptions(
        config=ProviderOptions(), models=["mock/a"], runs=1, stream=False,
        parallel=1, prompt="hi", prompt_file=None, prompt_dir=None,
        json=False, no_warmup=True, seed=None,
    )
    assert run_bench(opts, _Ok()) == 0