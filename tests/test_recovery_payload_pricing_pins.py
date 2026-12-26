"""Behavior pins: the recovery payload stays content (never the message
cap), the schema canonicalization defends the caller's dict, pricing
refuses malformed shapes at both doors, and the streaming pump refuses
an unbounded payload frame.
"""
import json

import httpx
import pytest

from llmkit import model_resolve
from llmkit.density import estimate_request, estimate_tokens
from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitMalformedResponseError,
    LLMKitProviderError,
    LLMKitRequestError,
    LLMKitStreamError,
    LLMKitStreamTimeoutError,
)
from llmkit.messages import (
    Message,
    Role,
    ToolResultBlock,
    ToolUseBlock,
    validate_messages,
)
from llmkit.model_info_parse import SCHEMA_VERSION, ModelInfo, ModelPricing
from llmkit.orchestration import aop_complete
from llmkit.pricing import coerce_pricing, compute_cost
from llmkit.providers.onnx.provider import OnnxProvider
from llmkit.stream_pump import SSEState, _process_sse_line
from llmkit.stream_session import _StreamSession
from llmkit.transport import ProviderTransport
from llmkit.types import ResponseSchema, StreamChunk, canonicalize_format_schema


# -- partial_text is content, not an error message: uncapped ----------------


def test_stream_error_partial_text_stays_whole():
    payload = "x" * 8000
    e = LLMKitStreamError("anthropic", None, "boom", partial_text=payload)
    assert e.partial_text == payload


def _session(text: str) -> _StreamSession:
    session = _StreamSession("stub", "m")
    session.note_chunk(StreamChunk(text=text))
    return session


def test_wrap_error_rides_the_full_buffer_on_an_existing_stream_error():
    session = _session("partial " * 800)
    err = LLMKitStreamTimeoutError("stub", "stalled")
    wrapped = session.wrap_error(err)
    assert wrapped is err
    assert err.partial_text == "partial " * 800


def test_wrap_error_wrapped_arm_rides_the_full_buffer():
    session = _session("kept " * 800)
    wrapped = session.wrap_error(RuntimeError("boom"))
    assert isinstance(wrapped, LLMKitStreamError)
    assert wrapped.partial_text == "kept " * 800


# -- the typed door for invalid-UTF-8 JSON bodies ---------------------------


def _fake_transport():
    self = type("T", (object,), {})()
    self._provider = type("P", (object,), {})()
    self._provider.provider_key = "stub"
    return self


def test_parse_json_refuses_invalid_utf8_typed():
    resp = httpx.Response(200, content=b'{"a": "\xff\xfe"}')
    with pytest.raises(LLMKitMalformedResponseError, match="UTF-8"):
        ProviderTransport.parse_json(_fake_transport(), resp)


# -- the SSE payload buffer is bounded --------------------------------------


def test_sse_line_pump_refuses_an_unbounded_payload():
    state = SSEState()
    lines = ["data: " + "x" * 3] * 400_000 + [""]
    with pytest.raises(LLMKitMalformedResponseError, match="exceeds"):
        for line in lines:
            for _ in _process_sse_line(state, line, "stub"):
                pass


def test_sse_line_pump_accepts_a_large_but_bounded_frame():
    state = SSEState()
    events = []
    # One near-cap line: the payload stays under _MAX_SSE_PAYLOAD_CHARS
    # and the joined dispatch stays one valid JSON value.
    for line in ["data: " + json.dumps({"v": "x" * 950_000}), ""]:
        events.extend(_process_sse_line(state, line, "stub"))
    assert len(events) == 1


# -- canonicalize_format_schema defends the caller's shapes -----------------


def test_canonicalize_dict_is_a_defensive_copy():
    body = {"type": "object", "properties": {}}
    _strict, _name, returned = canonicalize_format_schema(body)
    assert returned is not body
    assert returned == body


def test_responseschema_schema_is_a_deep_copy():
    schema = {"type": "object", "nested": {"a": [1]}}
    rs = ResponseSchema(strict=True, name="out", schema=schema)
    _strict, _name, returned = canonicalize_format_schema(rs)
    assert returned is not schema
    assert returned["nested"] is not schema["nested"]
    assert returned["nested"]["a"] is not schema["nested"]["a"]
    assert returned == schema


# -- pricing refuses malformed shapes at both doors -------------------------


def test_coerce_pricing_refuses_bad_modelpricing_rates():
    with pytest.raises(LLMKitConfigurationError, match="non-negative"):
        coerce_pricing("m", ModelPricing(input_per_million=-1.0, output_per_million=1.0))
    with pytest.raises(LLMKitConfigurationError, match="finite"):
        coerce_pricing("m", ModelPricing(
            input_per_million=float("nan"), output_per_million=1.0))
    with pytest.raises(LLMKitConfigurationError, match="non-negative"):
        coerce_pricing("m", ModelPricing(input_per_million=True, output_per_million=1.0))


def test_compute_cost_refuses_malformed_token_counts():
    prices = ModelPricing(input_per_million=1.0, output_per_million=1.0)
    with pytest.raises(LLMKitRequestError, match="non-negative integer"):
        compute_cost(prices, {"input_tokens": "3", "output_tokens": 1})
    with pytest.raises(LLMKitRequestError, match="non-negative integer"):
        compute_cost(prices, {"input_tokens": -2, "output_tokens": 1})
    with pytest.raises(LLMKitRequestError, match="non-negative integer"):
        compute_cost(prices, {"input_tokens": True, "output_tokens": 1})


def test_usage_shape_refusals_are_one_family():
    # The usage-shape taxonomy: provider-derived malformed token
    # data raises the request family at every boundary --
    # compute_cost, record_usage's shape gate, TokenUsage.accumulated
    # -- never ConfigurationError (a table/rate face stays
    # configuration; the wire-derived counts do not).
    from llmkit.client.usage import _validate_usage_shape
    from llmkit.types import TokenUsage

    prices = coerce_pricing("m", (1.0, 1.0))
    usage = {"input_tokens": "3", "output_tokens": 1}
    with pytest.raises(LLMKitRequestError):
        compute_cost(prices, usage)
    with pytest.raises(LLMKitRequestError):
        _validate_usage_shape("m", usage)
    with pytest.raises(LLMKitRequestError):
        TokenUsage().accumulated("m", usage, 0.5)


# -- the pre_flight hook sees the full call state ---------------------------


def test_aop_complete_pre_flight_sees_full_call_state():
    seen: dict[str, dict] = {}

    def _hook(*_args, **kwargs):
        seen["kwargs"] = kwargs

    async def _post(*_a, **_k):
        raise RuntimeError("stop-after-pre-flight")

    import asyncio

    with pytest.raises(RuntimeError, match="stop-after-pre-flight"):
        asyncio.run(aop_complete(
            provider=None, model="stub/m",
            messages=[Message(Role.USER, "hi")],
            url="http://x", headers={}, build_payload=lambda *a, **k: {},
            parse_response=lambda resp: {"ok": True}, post=_post,
            reasoning="disable", output_cap=128, model_info=None,
            pre_flight=_hook,
        ))
    assert seen["kwargs"]["reasoning"] == "disable"
    assert seen["kwargs"]["output_cap"] == 128
    assert seen["kwargs"]["model_info"] is None
    assert seen["kwargs"]["seed"] is None
    assert seen["kwargs"]["stop"] is None


# -- compose keeps the live row's server id (the ladder's alias law) ---------


def test_compose_keeps_the_live_rows_server_id():
    # The live row's server id wins over the requested alias -- the
    # ladder's alias law.
    row = ModelInfo(id="claude-haiku-4-5-20251001", provider="stub")
    composed = model_resolve.compose("anthropic", "claude-haiku-4-5", live=row)
    assert composed is not None
    assert composed.id == "claude-haiku-4-5-20251001"


# -- the boundary refuses a dangling result, never an open call --------------


def test_validate_messages_refuses_an_open_call_without_its_result():
    # The boundary closure law: every open call closes -- a call with
    # no matching ToolResultBlock before the conversation ends is
    # refused (providers reject it on the wire, same as a dangling
    # result).
    from llmkit.errors import LLMKitRequestError

    with pytest.raises(LLMKitRequestError, match="no matching ToolResultBlock"):
        validate_messages([
            Message(Role.ASSISTANT, [ToolUseBlock(id="t1", name="f", input={})])])


# -- the onnx recipe loader refuses an unknown task at load ------------------


class _DataPath:
    """Stands in for the loader's Path(__file__) chain: ``resolve()`` is
    self, every ``.parent`` is self, and "data" / "onnx_models.json"
    land on the crafted file."""

    def __init__(self, target):
        self._target = target

    def resolve(self):
        return self

    @property
    def parent(self):
        return self

    def __truediv__(self, other):
        return self._target if str(other) == "onnx_models.json" else self


def _load_recipes_with(tmp_path, monkeypatch, models: dict):
    target = tmp_path / "onnx_models.json"
    target.write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "models": models}),
        encoding="utf-8",
    )
    import llmkit.providers.onnx.provider as onnx_mod

    monkeypatch.setattr(onnx_mod, "Path", lambda p: _DataPath(target))
    provider = OnnxProvider.__new__(OnnxProvider)
    provider._load_recipes()
    return provider


def test_onnx_recipe_loader_refuses_unknown_task(tmp_path, monkeypatch):
    with pytest.raises(LLMKitConfigurationError, match="unknown task"):
        _load_recipes_with(tmp_path, monkeypatch, {"bad": {"task": "whisper"}})


def test_onnx_recipe_loader_accepts_a_bare_id_without_task_or_io(tmp_path, monkeypatch):
    # A bare id (neither task block nor io block) carries nothing to
    # validate: it still loads; a task-typed entry must carry its
    # task_config block (the load-time check).
    provider = _load_recipes_with(
        tmp_path, monkeypatch, {"ok": {}})
    assert "ok" in provider._recipes


# -- the pre_flight forward respects the hook's signature --------------------


def test_aop_complete_pre_flight_old_arity_hooks_keep_running():
    import asyncio

    seen = []

    def _hook(model, messages, options, format_schema, tools, tool_choice,
              *, seed, stop):
        seen.append((seed, stop))

    async def _post(*_a, **_k):
        raise RuntimeError("stop-after-pre-flight")

    with pytest.raises(RuntimeError, match="stop-after-pre-flight"):
        asyncio.run(aop_complete(
            provider=None, model="stub/m",
            messages=[Message(Role.USER, "hi")],
            url="http://x", headers={}, build_payload=lambda *a, **k: {},
            parse_response=lambda resp: {}, post=_post,
            seed=7, stop=["S"], pre_flight=_hook,
        ))
    assert seen == [(7, ["S"])]


# -- estimate_request tags roles ---------------------------------------------


def test_estimate_request_tags_roles():
    assert estimate_request([Message(Role.USER, "hi")]).tokens == \
        estimate_tokens("USER: hi").tokens


def test_estimate_request_counts_call_ids():
    # Providers serialize tool-use calls (id, name, input) on the wire;
    # the envelope counts them.
    plain = estimate_request([Message(Role.ASSISTANT, "x")]).tokens
    call = estimate_request([
        Message(Role.ASSISTANT,
                [ToolUseBlock(id="toolu_01", name="f", input={})]),
        Message(Role.TOOL,
                [ToolResultBlock(tool_call_id="toolu_01", content="r")]),
    ]).tokens
    assert call > plain


def test_estimate_request_counts_result_ids():
    def _req(call_id: str) -> int:
        return estimate_request([
            Message(Role.ASSISTANT,
                    [ToolUseBlock(id=call_id, name="f", input={})]),
            Message(Role.TOOL, [ToolResultBlock(tool_call_id=call_id,
                                                content="plain result")]),
        ]).tokens
    assert _req("toolu_01") > _req("t")


def test_stub_degradation_warns_on_the_broken_registry(monkeypatch, caplog):
    import logging

    import llmkit.capabilities as caps_mod
    from llmkit.model_info import _provider_declares_stub

    def _broken(_cls):
        raise TypeError("boom")

    monkeypatch.setattr(caps_mod, "capabilities_of", _broken)
    with caplog.at_level(logging.WARNING):
        assert _provider_declares_stub("openai") is False
    assert "stub declaration read failed" in caplog.text


def test_output_cap_bundled_arm_carries_the_floor():
    from llmkit.output_cap import CAP_SOURCE_BUNDLE, output_cap_for

    info = ModelInfo(id="tiny", provider="stub", context_window=1,
                     default_max_tokens=1)
    # A tiny window floors the half-window fraction to 0; the
    # bundled arm carries the same never-zero law the calculated
    # arm has (a zero cap would refuse every call).
    cap = output_cap_for("mock", info)
    assert cap.source == CAP_SOURCE_BUNDLE
    assert cap.tokens == 1


def test_anthropic_sse_content_block_start_refuses_bool_index():
    from llmkit.providers.anthropic.sse import _handle_content_block_start

    with pytest.raises(LLMKitMalformedResponseError):
        _handle_content_block_start(
            {"index": True, "content_block": {"type": "text"}}, {},
        )


def test_gemini_translate_ignores_non_list_method_map():
    from llmkit.providers.gemini.models import translate_gemini_entry

    # A dict would membership-test KEYS and a scalar its
    # characters, either silently flipping a flag: only a declared
    # list reads (completion=True), anything else leaves the flags
    # to the ladder.
    entry = {"name": "models/m1", "supportedGenerationMethods": {
        "generateContent": True}}
    row = translate_gemini_entry(entry, provider_key="gemini")
    assert row.api_caps == {}
    assert "completion" not in row.api_caps
    assert row.raw == entry


def test_gemini_parser_refuses_non_dict_candidate():
    from llmkit.providers.gemini.parse import _handle_gemini_sse_event, _parse_response

    with pytest.raises(LLMKitProviderError):
        _handle_gemini_sse_event({"candidates": ["x"]})
    with pytest.raises(LLMKitProviderError):
        _parse_response("gemini", "m", {"candidates": ["x"]})


def test_mock_close_chains_to_the_base_close(monkeypatch):
    from llmkit.providers.mock.provider import MockLLMProvider

    p = MockLLMProvider()  # type: ignore[call-arg]
    torn_down = []
    monkeypatch.setattr(p._transport, "close",
                        lambda: torn_down.append(True))
    p.calls.clear()
    p.close()
    # The chain: the record append rides AND the base close reaches
    # the transport teardown (each of close/aclose closes only its
    # own client).
    assert any(c.method == "close" for c in p.calls)
    assert torn_down == [True]


def test_bench_parallel_records_a_failed_factory_as_data():
    from llmkit.cli_bench import run_bench
    from llmkit.cli_options import BenchOptions

    opts = BenchOptions(models=["m"], runs=1, prompt="ping",
                        parallel=2)

    def _broken_factory():
        raise RuntimeError("no client")

    # The boundary face: a factory failure is a DATA cell in the
    # report (outcome=error, the exit policy reads it), never an
    # abandoned run: the worker's lazy build rides outside
    # _one_call's own boundary (production passes
    # untracked_builder; the fallback is the test-double face
    # the docstring names).
    rc = run_bench(opts, object(), client_factory=_broken_factory)
    assert rc == 1


def test_density_calibration_import_refuses_typed(monkeypatch):
    from llmkit import density

    def _absent(name):
        raise ModuleNotFoundError(f"No module named {name!r}")
    monkeypatch.setattr(density.resources, "files", _absent)
    monkeypatch.setattr(density.resources, "files", _absent)
    with pytest.raises(LLMKitConfigurationError):
        density._read_and_validate_families()


def test_anthropic_model_listing_walks_two_pages():
    from types import SimpleNamespace

    from llmkit.providers.anthropic.provider import AnthropicProvider

    class _TwoPageTransport:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def get(self, url: str, headers: dict[str, str] | None = None):
            self.calls.append(url)
            return SimpleNamespace(status_code=200)

        def parse_json(self, resp: object) -> dict:
            if len(self.calls) == 1:
                return {"data": [{"id": "m1", "type": "model"}],
                        "has_more": True}
            return {"data": [{"id": "m2", "type": "model"}],
                    "has_more": False}

    p = AnthropicProvider(api_key="test-key")  # type: ignore[call-arg]
    p._transport = _TwoPageTransport()  # type: ignore[assignment]
    infos = p.list_models_full()
    assert [m.id for m in infos] == ["m1", "m2"]
    assert p._transport.calls[1].endswith("after=m1")  # type: ignore[attr-defined]


def test_anthropic_listing_hostile_cursor_refuses_typed():
    from types import SimpleNamespace

    from llmkit.providers.anthropic.provider import AnthropicProvider

    class _HostileTransport:
        def __init__(self) -> None:
            self.calls = 0

        def get(self, url: str, headers: dict[str, str] | None = None):
            self.calls += 1
            return SimpleNamespace(status_code=200)

        def parse_json(self, resp: object) -> dict:
            # A truthy has_more whose last cursor is not a string:
            # the walk must end (one fetch) and the hostile entry
            # must refuse typed at the translate face, never escape
            # a bare TypeError.
            return {"data": [{"id": 123, "type": "model"}],
                    "has_more": True}

    p = AnthropicProvider(api_key="test-key")  # type: ignore[call-arg]
    t = _HostileTransport()
    p._transport = t  # type: ignore[assignment]
    with pytest.raises(LLMKitMalformedResponseError):
        p.list_models_full()
    assert t.calls == 1


def test_gemini_unsupported_option_message_names_the_extracted_keys():
    from llmkit.errors import LLMKitRequestError
    from llmkit.providers.gemini.convert import _build_generation_config

    with pytest.raises(LLMKitRequestError) as caught:
        _build_generation_config({"max_token": 100}, None)
    msg = str(caught.value)
    assert "max_token" in msg
    assert "store" in msg and "safety_settings" in msg


def test_gemini_seed_option_maps_through():
    from llmkit.providers.gemini.convert import _build_generation_config

    gc = _build_generation_config({"seed": 42}, None)
    assert gc.get("seed") == 42


def test_inject_deepcopy_recursion_refuses_typed():
    import llmkit.schema_utils as schema_utils
    from llmkit.errors import LLMKitRequestError

    class _Bad:
        def __deepcopy__(self, memo: dict) -> "_Bad":
            raise RecursionError("boom")

    with pytest.raises(LLMKitRequestError):
        schema_utils.inject_additional_properties_false({"a": _Bad()})
