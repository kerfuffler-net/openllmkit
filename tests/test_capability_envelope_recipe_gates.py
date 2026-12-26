"""Pins for the review-cure faces: the typed capability contract, the
provider envelope gates, the load-time recipe checks, the module-cache
teardown, and the bench measurement contracts."""
import io as _io
import json as _json
import os
from types import SimpleNamespace

import pytest

from llmkit.capabilities import ProviderCapabilities
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitProviderError,
)


def _cls(key):
    from llmkit.providers import PROVIDER_REGISTRY, _populate_registry
    if not PROVIDER_REGISTRY:
        _populate_registry()
    return PROVIDER_REGISTRY[key]


# -- capabilities: the typed flag contract ----------------------------

def test_capabilities_refuses_non_bool_flags():
    with pytest.raises(LLMKitConfigurationError):
        ProviderCapabilities(reasoning=1)
    with pytest.raises(LLMKitConfigurationError):
        ProviderCapabilities(reasoning_text="yes")


def test_capabilities_accepts_bools_and_stays_frozen():
    caps = ProviderCapabilities(reasoning=True)
    assert caps.reasoning is True
    with pytest.raises(Exception):  # noqa: B017 -- frozen dataclass contract
        caps.reasoning = False


def test_live_listing_providers_declare_supports_model_list():
    for key in ("ollama", "anthropic", "openai", "vllm", "gemini"):
        assert _cls(key).capabilities.supports_model_list is True, key


# -- ollama: the typed envelope faces ---------------------------------

def test_thinking_refuses_non_string():
    from llmkit.providers.ollama.convert import _ollama_response_to_chat
    data = {"message": {"content": "hi", "thinking": 4}}
    with pytest.raises(LLMKitProviderError, match="thinking"):
        _ollama_response_to_chat("ollama", "m", data)


def test_thinking_empty_reads_none_and_string_rides():
    from llmkit.providers.ollama.convert import _ollama_response_to_chat
    blank = _ollama_response_to_chat(
        "ollama", "m", {"message": {"content": "hi", "thinking": ""}})
    assert blank.reasoning is None
    real = _ollama_response_to_chat(
        "ollama", "m", {"message": {"content": "hi", "thinking": "hm"}})
    assert real.reasoning == "hm"


class _ShowResp:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload

    def json(self):
        return self._payload


class _ShowHost:
    """The faces _fetch_show_uncached touches (transport, cache writes)."""

    provider_key = "ollama"
    base_url = "http://mock-show"
    capabilities = ProviderCapabilities(api_capabilities_exhaustive=True)

    class _T:
        def post(self, url, json=None, headers=None):
            return _ShowResp({"model": "m"})

        def parse_json(self, resp):
            return resp.json()

    _transport = _T()

    def _headers(self):
        return {}

    def _remember_show(self, model_id, info):
        pass

    def _private_info_copy(self, info):
        return info

    def _http_error(self, resp):
        return LLMKitProviderError(self.provider_key, resp.status_code, "http")


def test_fetch_show_types_translate_faults(monkeypatch):
    import llmkit.models as _models

    def _boom(*a, **k):
        raise ValueError("bad entry")

    monkeypatch.setattr(_models, "translate_ollama_entry", _boom)
    from llmkit.providers.ollama.models_api import OllamaModelsApi
    with pytest.raises(LLMKitProviderError, match="translate failed"):
        OllamaModelsApi._fetch_show_uncached(_ShowHost(), "m")


# -- onnx: cache teardown, recipe load-time checks, ping --------------

def test_onnx_clear_caches_empty_module_state():
    from llmkit.providers.onnx import embed_io, whisper_mel
    embed_io._TOKENIZER_CACHE["/tmp/x"] = object()
    whisper_mel._MEL_CACHE[(1.0, 80)] = object()
    embed_io.clear_caches()
    whisper_mel.clear_caches()
    assert embed_io._TOKENIZER_CACHE == {}
    assert whisper_mel._MEL_CACHE == {}


def _recipes_host(monkeypatch, doc):
    from llmkit.providers.onnx import provider as onnx_provider
    monkeypatch.setattr(
        onnx_provider.json, "load",
        lambda f: _json.loads(_io.StringIO(doc).read()))
    return onnx_provider.OnnxProvider


def test_recipe_transcription_without_task_config_refuses_at_load(monkeypatch):
    doc = _json.dumps({
        "schema_version": 4,
        "models": {"m1": {"task": "transcription"}},
    })
    OnnxProvider = _recipes_host(monkeypatch, doc)
    h = type("H", (), {})()
    with pytest.raises(LLMKitConfigurationError, match="task_config"):
        OnnxProvider._load_recipes(h)
    assert not hasattr(h, "_recipes")


def test_recipe_synthesis_without_task_config_refuses_at_load(monkeypatch):
    doc = _json.dumps({
        "schema_version": 4,
        "models": {"m2": {"task": "synthesis"}},
    })
    OnnxProvider = _recipes_host(monkeypatch, doc)
    with pytest.raises(LLMKitConfigurationError, match="task_config"):
        OnnxProvider._load_recipes(type("H", (), {})())


def test_recipe_junk_task_config_refuses_at_load(monkeypatch):
    doc = _json.dumps({
        "schema_version": 4,
        "models": {"m3": {"io": {"input": {}, "output": {}},
                           "task_config": 7}},
    })
    OnnxProvider = _recipes_host(monkeypatch, doc)
    with pytest.raises(LLMKitConfigurationError, match="not a mapping"):
        OnnxProvider._load_recipes(type("H", (), {})())


def test_recipe_well_formed_task_entry_loads(monkeypatch):
    doc = _json.dumps({
        "schema_version": 4,
        "models": {"m4": {"task": "transcription",
                          "task_config": {"encoder": "e.onnx",
                                          "decoder": "d.onnx"}}},
    })
    OnnxProvider = _recipes_host(monkeypatch, doc)
    h = type("H", (), {})()
    OnnxProvider._load_recipes(h)
    assert h._recipes["m4"]["task"] == "transcription"


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="the unreadable-dir face needs a POSIX non-root user")
def test_onnx_ping_requires_readable_dir(tmp_path):
    from llmkit.providers.onnx.provider import OnnxProvider

    class _H:
        provider_key = "onnx"
        _model_dir = tmp_path

    assert OnnxProvider.ping(_H())["healthy"] is True
    tmp_path.chmod(0o000)
    try:
        readable = OnnxProvider.ping(_H())["healthy"]
    finally:
        tmp_path.chmod(0o700)
    assert readable is False


# -- bench: the measurement-contract faces ----------------------------

def test_ttft_recorded_when_stream_fails_mid_stream():
    from llmkit.cli_bench import BenchOutcome, _one_call

    class _Client:
        def complete_stream(self, messages, model, seed=None):
            yield SimpleNamespace(usage=None)
            raise RuntimeError("mid-stream death")

    rec = _one_call(_Client(), "m", "p", stream=True, seed=None)
    assert rec.outcome is BenchOutcome.ERROR
    assert rec.error == "RuntimeError"
    assert rec.ttft_s is not None and rec.ttft_s > 0
    assert rec.latency_s is not None


def test_zero_latency_cell_excluded_from_rate_list():
    from llmkit.cli_bench import BenchOutcome, BenchRecord, _aggregate
    cells = [
        BenchRecord(model="m", prompt_chars=1, estimated_prompt_tokens=0,
                    estimate_confidence="n/a", outcome=BenchOutcome.ANSWERED,
                    error=None, latency_s=0.0, ttft_s=None,
                    usage={"output_tokens": 5, "input_tokens": 1},
                    cost_usd=None),
        BenchRecord(model="m", prompt_chars=1, estimated_prompt_tokens=0,
                    estimate_confidence="n/a", outcome=BenchOutcome.ANSWERED,
                    error=None, latency_s=1.0, ttft_s=None,
                    usage={"output_tokens": 10, "input_tokens": 1},
                    cost_usd=None),
    ]
    report = _aggregate(cells)
    rates = report["end_to_end_tokens_per_s"]
    # The zero-latency cell is excluded from the rate list (quantile
    # interpolation cannot carry inf); the served cell drives the
    # stats.
    assert rates["median"] == 10.0
    assert rates["p10"] == rates["p90"] == 10.0


# -- CLI: interrupt face during parsing -------------------------------

def test_ctrl_c_during_parse_args_is_uniform(monkeypatch, capsys):
    import llmkit.cli as cli_module

    class _Parser:
        def parse_args(self, argv):
            raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "build_parser", lambda: _Parser())
    code = cli_module.main(["chat"])
    assert code == cli_module.EXIT_INTERRUPTED
    err = capsys.readouterr().err
    assert "[interrupted]" in err


def test_stream_thinking_refuses_non_string_and_string_rides():
    import json as _line_json

    from llmkit.errors import LLMKitProviderError
    from llmkit.providers.ollama.provider import _step_ollama_stream_line
    from llmkit.stream_lifecycle import StreamLifecycle

    def _run(thinking):
        line = _line_json.dumps(
            {"message": {"content": "x", "thinking": thinking}})
        gen = _step_ollama_stream_line(
            line, "ollama", StreamLifecycle("ollama"), [],
            include_reasoning=None)
        return next(gen)

    with pytest.raises(LLMKitProviderError, match="thinking") as excinfo:
        _run(4)
    # Exact family: Malformed subclasses ProviderError, so the bare
    # raises() face cannot discriminate the flip's family.
    assert excinfo.type is LLMKitProviderError
    chunk = _run("hm")
    assert chunk.reasoning == "hm"


def test_onnx_close_spares_module_caches():
    import threading

    from llmkit.providers.onnx import embed_io, whisper_mel
    from llmkit.providers.onnx.provider import OnnxProvider

    p = OnnxProvider.__new__(OnnxProvider)
    p._session_lock = threading.Lock()
    p._sessions = {}
    p._transcribers = {}
    p._speakers = {}
    # The base close bridges a transport: a no-op stub keeps the pin
    # on the cache-wiring face.
    p._transport = type("_T", (), {"close": lambda self: None})()
    embed_io._TOKENIZER_CACHE["/tmp/x"] = object()
    whisper_mel._MEL_CACHE[(1.0, 80)] = object()
    try:
        # close() tears down the instance's own state only: the
        # module-level caches are shared and content-keyed, so one
        # instance's teardown must not drop another's live entries.
        OnnxProvider.close(p)
        assert embed_io._TOKENIZER_CACHE["/tmp/x"] is not None
        assert whisper_mel._MEL_CACHE
    finally:
        embed_io._TOKENIZER_CACHE.pop("/tmp/x", None)
        whisper_mel._MEL_CACHE.pop((1.0, 80), None)


def test_failed_parallel_build_records_prompt_chars(capsys):
    import json as _report_json

    from llmkit.cli_bench import run_bench
    from llmkit.cli_options import BenchOptions

    opts = BenchOptions(
        models=["mock/a"], prompt="hello there", runs=1,
        stream=False, parallel=2, json=True, no_warmup=True, seed=None,
    )

    def _boom():
        raise RuntimeError("no client")

    run_bench(opts, None, client_factory=_boom)
    records = _report_json.loads(capsys.readouterr().out)["records"]
    assert records[0]["prompt_chars"] == len("hello there")
    assert records[0]["error"].startswith("client factory failed")


def test_transport_fail_open_writes_stderr(capsys):
    from llmkit import COMPLETE_CAPABILITY, LLMKitProviderError
    from llmkit.cli_helpers.capability import check_model_capability

    class _Boom:
        def list_models_full(self, provider=None):
            raise LLMKitProviderError("openai", 503, "boom")

    ok, _reason = check_model_capability(
        "openai/gpt-4o-mini", COMPLETE_CAPABILITY, _Boom(),
        policy="inherit")
    assert ok is True
    assert "unverified" in capsys.readouterr().err


def test_lazy_version_defers_resolution_until_first_access():
    import subprocess
    import sys

    # A fresh interpreter: the assertion must hold BEFORE any access,
    # in-process module state would already be resolved by other tests.
    probe = (
        "import llmkit;"
        "assert '__version__' not in vars(llmkit), 'eager at import';"
        "v = llmkit.__version__;"
        "assert isinstance(v, str) and v;"
        "assert vars(llmkit)['__version__'] == v, 'not cached after access'"
    )
    run = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
