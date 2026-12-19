"""The rc60 cure-wave pins (the finder-27 stream).

Every pin rides a live-probed premise from the r27 triage; the
thread-safety, typed-boundary, and CLI-hygiene contracts pin the cures
beside their existing suites.
"""
from __future__ import annotations

import asyncio
import json
import threading

import pytest

from llmkit import AsyncLLMClient, ClientConfig, LLMClient, Message, Role
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitRequestError,
)


# -- the jitter lock (retry thread-safety) ------------------------------------


def test_jitter_seed_stays_deterministic_under_the_lock():
    import llmkit.retry as retry

    # The seeded determinism contract holds unchanged, and the shared
    # generator reads only under the module lock.
    retry.seed_jitter(42)
    first = retry._jitter_rng.random()
    retry.seed_jitter(42)
    second = retry._jitter_rng.random()
    assert first == second
    assert isinstance(retry._jitter_lock, type(threading.Lock()))


def test_concurrent_retry_waits_stay_bounded():
    import llmkit.retry as retry

    retry.seed_jitter(7)
    barrier = threading.Barrier(4)
    seen: list[float] = []

    def worker():
        barrier.wait()
        for _ in range(200):
            seen.append(retry._compute_retry_wait(2, 0.5, 10.0))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(seen) == 800
    # The budget cap still binds every wait (jitter applied after
    # capping cannot exceed the budget).
    assert all(0.0 <= w <= 10.0 for w in seen)


# -- the async pricing walk (the event-loop elasticity) ----------------------


def test_async_record_usage_prices_off_the_event_loop():
    client = AsyncLLMClient(ClientConfig(
        default_provider="mock", default_model="mock/helmsman",
        cost_tracking=True,
    ))
    orig = client._resolve_recorded_cost

    def spy(model_name, usage, cost, provider_key=None):
        spy.thread = threading.get_ident()
        return orig(model_name, usage, cost, provider_key)

    spy.thread = None
    client._resolve_recorded_cost = spy

    async def run():
        await client.record_usage(
            "mock/helmsman", {"input_tokens": 10, "output_tokens": 2})

    loop_thread = threading.get_ident()
    asyncio.run(run())
    # The pricing walk ran on a worker thread (the client's sync
    # threading.Lock never holds the event-loop thread).
    assert spy.thread is not None
    assert spy.thread != loop_thread


# -- the tracked builders (the ExitStack race + the bench faces) --------------


class _CloseCountClient(LLMClient):
    """A mock client that counts its closes."""

    def __init__(self, counter: dict[str, int]):
        super().__init__(ClientConfig(
            default_provider="mock", default_model="mock/helmsman",
        ))
        self._counter = counter

    def close(self) -> None:
        self._counter["closes"] += 1
        super().close()


def test_concurrent_build_client_tracked_registers_exactly_once(monkeypatch):
    from llmkit import cli_client

    class _Stub:
        def __init__(self):
            self.closed = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

        def close(self):
            self.closed += 1

    monkeypatch.setattr(cli_client, "_build_client", lambda opts: _Stub())

    # The module-atexit face spies under monkeypatch: the caller's
    # flag resets below, so the FIRST tracked caller registers the
    # stack exactly once -- observed through the spy, independent of
    # what earlier tests registered.
    registers: list = []
    monkeypatch.setattr(cli_client.atexit, "register", lambda fn: registers.append(fn))
    cli_client._atexit_registered = False
    before = len(cli_client._cleanup_stack._exit_callbacks)
    barrier = threading.Barrier(6)
    built: list = []
    lock = threading.Lock()

    def worker():
        barrier.wait()
        c = cli_client.build_client_tracked(None)
        with lock:
            built.append(c)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Every concurrent caller registered exactly once (no dropped
    # cleanup, no double atexit): the stack grew by N, all distinct,
    # and the EXIT face holds exactly one cleanup-stack close callback
    # (a torn check-then-set under concurrency would register a
    # duplicate handler).
    after = len(cli_client._cleanup_stack._exit_callbacks)
    assert after - before == 6
    assert len({id(c) for c in built}) == 6
    # The EXIT face holds exactly one atexit registration (a torn
    # check-then-set under concurrency would register a duplicate
    # handler): the spy observes the register call directly.
    assert len(registers) == 1


def test_bench_worker_clients_close_once_with_the_pool(capsys):
    from llmkit.cli_bench import run_bench
    from llmkit.cli_client import build_client_untracked
    from llmkit.cli_options import BenchOptions, options_for
    from llmkit.cli_parser import build_parser
    import time

    opts = options_for(build_parser().parse_args(
        ["bench", "mock/helmsman", "--runs", "2", "--parallel", "2",
         "--json"]))
    assert isinstance(opts, BenchOptions)
    closes = {"closes": 0}
    bench_client = LLMClient(ClientConfig(
        default_provider="mock", default_model="mock/helmsman",
    ))
    rc = run_bench(
        opts, bench_client,
        # A slow build pins worker engagement: a fast build lets one
        # worker serve both cells before the second spawns, and the
        # close count would read 1.
        client_factory=lambda: (time.sleep(0.05),
                                _CloseCountClient(closes))[1],
    )
    capsys.readouterr()
    assert rc == 0
    # Two cells (2 runs) drive two worker threads through the bound
    # pool: the bench's own products (two workers) close exactly
    # once each with the pool.
    assert closes["closes"] == 2
    # The untracked face: the pool's products never ride the stack --
    # the process-exit close cannot fire again on them. The stack's
    # callback count is unchanged across the direct call: a builder
    # that secretly tracked would push an entry right here.
    import llmkit.cli_client as cli_client

    stack_before = len(cli_client._cleanup_stack._exit_callbacks)
    client = build_client_untracked(opts.config)
    client.close()
    stack_after = len(cli_client._cleanup_stack._exit_callbacks)
    assert stack_after == stack_before


def test_bench_interrupt_does_not_close_an_in_flight_client(
        monkeypatch, capsys):
    import llmkit.bench.runs as bench_mod
    from llmkit.cli_options import options_for
    from llmkit.cli_parser import build_parser

    opts = options_for(build_parser().parse_args(
        ["bench", "mock/helmsman", "--runs", "1", "--parallel", "2",
         "--json", "--no-warmup"]))

    class _Stub:
        def __init__(self):
            self.closed = 0
            self.token = "worker-client"

        def close(self):
            self.closed += 1

    built: list[_Stub] = []

    def factory():
        s = _Stub()
        built.append(s)
        return s

    def _boom(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(bench_mod, "_one_call", _boom)
    with pytest.raises(KeyboardInterrupt):
        bench_mod.run_bench(opts, _Stub(), client_factory=factory)
    capsys.readouterr()
    # The interrupt arm matches its own comment: only a settled pool
    # closes the factory products; an in-flight worker's client stays
    # unclosed (the use-after-close race).
    assert len(built) == 1
    assert built[0].closed == 0


# -- the schema named-backreference faces -------------------------------------


def test_named_and_subroutine_backreferences_refuse_typed():
    from llmkit.schema_utils import _validate_pattern

    for bad in (r"(?<year>\d{4})-(?P=year)", r"\k<name>", r"\k'name'",
                r"\k{name}", r"\g<name>"):
        with pytest.raises(LLMKitRequestError, match="backreference"):
            _validate_pattern(bad, "$.pattern")
    # A clean pattern still rides (the scan only refuses the
    # unsupported features).
    _validate_pattern(r"a{2,4}", "$.pattern")


# -- the ollama show_concurrency gate ------------------------------------------


def test_ollama_show_concurrency_refuses_bool_and_non_int():
    from llmkit.providers.ollama.provider import OllamaProvider

    with pytest.raises(LLMKitConfigurationError, match="show_concurrency"):
        OllamaProvider(base_url="http://127.0.0.1:1", show_concurrency=True)
    with pytest.raises(LLMKitConfigurationError, match="show_concurrency"):
        OllamaProvider(base_url="http://127.0.0.1:1", show_concurrency=3.5)
    p = OllamaProvider(base_url="http://127.0.0.1:1", show_concurrency=2)
    assert p._show_concurrency == 2


# -- the onnx boundary doors (typed elements / dict options) -------------------


def test_onnx_embed_elements_type_at_the_door(tmp_path):
    from llmkit.providers.onnx.provider import OnnxProvider

    prov = OnnxProvider(model_dir=str(tmp_path))
    # The doors sit before the session/contract lookups: no install
    # state is needed to answer.
    with pytest.raises(LLMKitRequestError, match="texts\\[1\\] must be a str"):
        prov.embed("m", ["ok", 3])
    with pytest.raises(LLMKitRequestError, match="images\\[0\\] must be bytes"):
        prov.embed_images("m", ["not-bytes"])


def test_onnx_options_doors_refuse_non_dict(tmp_path):
    from llmkit.providers.onnx.provider import OnnxProvider

    prov = OnnxProvider(model_dir=str(tmp_path))
    with pytest.raises(LLMKitRequestError, match="options must be a dict"):
        prov.transcribe("m", b"x", options=[])
    with pytest.raises(LLMKitRequestError, match="options must be a dict"):
        prov.speak("m", "hi", options="fast")


# -- the mock scripted reasoning_info door -------------------------------------


def test_mock_scripted_reasoning_info_refuses_bad_shapes():
    from llmkit.providers.mock.provider import MockLLMProvider
    from llmkit.request import CompletionRequest

    req = CompletionRequest(
        model="mock/helmsman", messages=[Message(Role.USER, "hi")])
    mock = MockLLMProvider(responses={
        "complete": {"_mock_chat_response": True, "text": "hi",
                     "reasoning_info": "oops"},
    })
    with pytest.raises(LLMKitRequestError, match="reasoning_info"):
        mock.complete(req)

    mock2 = MockLLMProvider(responses={
        "complete": {"_mock_chat_dict": True, "text": "hi",
                     "reasoning_info": {"unknown_field": 1}},
    })
    with pytest.raises(LLMKitRequestError, match="reasoning_info"):
        mock2.complete(req)


# -- the CLI tilde homes --------------------------------------------------------


def test_media_paths_expand_tilde(tmp_path, monkeypatch):
    from llmkit.cli_helpers.capped_read import read_capped_file

    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "clip.wav").write_bytes(b"abc")
    data, err = read_capped_file(
        "~/clip.wav", 100,
        cannot_read=lambda p, e: f"unreadable: {p}",
        over_cap=lambda p, c: f"over cap {p}",
    )
    assert data == b"abc" and err is None


def test_load_format_schema_expands_tilde(tmp_path, monkeypatch):
    from llmkit.cli_helpers.complete import load_format_schema

    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "schema.json").write_text(
        json.dumps({"type": "object"}))
    schema, err = load_format_schema("~/schema.json")
    assert err is None
    assert schema is not None
    assert schema.name == "schema"
    assert schema.strict is True


# -- the stop door ---------------------------------------------------------------


def test_openai_stop_elements_refuse_empty_and_wrong_shape():
    from llmkit.providers.openai.convert import _build_payload

    msg = Message(Role.USER, "hi")
    with pytest.raises(LLMKitRequestError, match="stop must be"):
        _build_payload("m", [msg], stream=False, stop="")
    with pytest.raises(LLMKitRequestError, match="stop must be"):
        _build_payload("m", [msg], stream=False, stop=["a", ""])
    with pytest.raises(LLMKitRequestError, match="stop must be"):
        _build_payload("m", [msg], stream=False, options={"stop": ""})
    # The plain face rides (a non-empty list passes the door).
    payload = _build_payload("m", [msg], stream=False, stop=["a"])
    assert payload["stop"] == ["a"]


# -- the lookup constructor guard -------------------------------------------------


def test_load_complete_system_expands_tilde(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from llmkit.cli_helpers.complete import load_complete_system

    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "sys.txt").write_text("be terse")
    (tmp_path / "schema.json").write_text(json.dumps({"type": "object"}))
    loaded, _err = load_complete_system(SimpleNamespace(
        system=None, system_file="~/sys.txt",
        format_schema="~/schema.json"))
    assert _err is None
    assert loaded is not None
    system, schema = loaded
    assert system == "be terse"
    assert schema is not None



def test_model_info_lookup_degrades_on_unresolvable_keys():
    from llmkit.model_info import ModelInfoLookup

    # The ladder's degrade contract: an unresolvable key constructs,
    # and the bundle read answers the honest negative (the missing
    # file warns once; the caller degrades) -- a fatal constructor
    # face would break the designed degrade path.
    assert ModelInfoLookup(42).lookup("x") is None
    # A falsy string still refuses loud at the bundle read (the
    # documented fail-loud face).
    with pytest.raises(LLMKitConfigurationError, match="name a bundle"):
        ModelInfoLookup("").lookup("x")
