"""Pins for the cures wave: the tool-graph closure half, the walk-law
tool-name maps, compose()'s empty-exhaustive verdict, the vllm route
prefix, the translate int guards, the compute_cost datetime face, the
error-cap floor, the Gemini payload-shape guards, the batch-embed
parity, the pump close-quiet contract, the finish_reason table seal,
the bench parse-time gate, and the CLI embed count guards."""

from __future__ import annotations

import argparse
import datetime

import pytest

from llmkit.errors import (
    LLMKitMalformedResponseError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.messages import Message, Role, ToolResultBlock, ToolUseBlock


# -- the tool-graph closure half (messages.py) ------------------------------


def test_validate_messages_refuses_calls_that_never_close():
    from llmkit.messages import validate_messages

    with pytest.raises(LLMKitRequestError, match="no matching ToolResultBlock"):
        validate_messages([
            Message(Role.USER, "go"),
            Message(Role.ASSISTANT, [ToolUseBlock(id="c1", name="f", input={})]),
        ])


def test_validate_messages_accepts_cross_turn_reuse_fully_closed():
    from llmkit.messages import validate_messages

    validate_messages([
        Message(Role.USER, "go"),
        Message(Role.ASSISTANT, [ToolUseBlock(id="c1", name="f", input={})]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="ok")]),
        Message(Role.ASSISTANT, [ToolUseBlock(id="c1", name="g", input={})]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="ok2")]),
    ])


# -- the walk-law tool-name maps (both converters) --------------------------


def test_gemini_converter_reuse_maps_by_nearest_call():
    from llmkit.providers.gemini.convert import _messages_to_gemini

    _system, contents = _messages_to_gemini([
        Message(Role.USER, "q"),
        Message(Role.ASSISTANT, [ToolUseBlock(id="c1", name="first", input={})]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="1")]),
        Message(Role.ASSISTANT, [ToolUseBlock(id="c1", name="second", input={})]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="2")]),
    ])
    names = [
        p["functionResponse"]["name"]
        for c in contents for p in c.get("parts", [])
        if isinstance(p, dict) and "functionResponse" in p
    ]
    assert names == ["first", "second"]


def test_ollama_converter_reuse_maps_by_nearest_call():
    import llmkit.providers.ollama.convert as oc
    from llmkit.providers.ollama.convert import _messages_to_ollama

    out = _messages_to_ollama([
        Message(Role.ASSISTANT, [ToolUseBlock(id="c1", name="first", input={})]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="1")]),
        Message(Role.ASSISTANT, [ToolUseBlock(id="c1", name="second", input={})]),
        Message(Role.TOOL, [ToolResultBlock(tool_call_id="c1", content="2")]),
    ])
    names = [m["tool_name"] for m in out if m.get("role") == "tool"]
    assert names == ["first", "second"]
    # The pre-pass index is gone: registration lives in the walk.
    assert not hasattr(oc, "_build_tool_name_index")


# -- compose(): an empty exhaustive set is the server's verdict -------------


def test_compose_empty_exhaustive_caps_honor_the_verdict():
    from llmkit.model_info import ModelInfo, get_lookup
    from llmkit.model_resolve import compose

    lk = get_lookup("openai")
    mid = next(
        m.id for m in lk.iter_models()
        if m.context_window is not None
        and any(v is True
                for v in (m.raw or {}).get("capabilities", {}).values())
    )
    live = ModelInfo(
        id=mid, provider="openai",
        api_caps={}, api_caps_exhaustive=True,
    )
    row = compose("openai", mid, live)
    # The server's exhaustive empty set replaces the ladder [spec 050]:
    # the bundled True flags must not re-attach.
    assert not any(v is True for v in row.capabilities.values())
    assert row.field_sources["capabilities"] == "live"


# -- vllm exact_tokens: the route prefix sheds ------------------------------


def test_exact_tokens_strips_the_vllm_route_prefix():
    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)
    calls: list[tuple[str, dict]] = []

    class FakeTransport:
        def post(self, url, json=None, headers=None):
            calls.append((url, json))

            class R:
                status_code = 200

                def json(self):
                    return {"count": 7}

            return R()

        @staticmethod
        def parse_json(resp):
            return resp.json()

    p._transport = FakeTransport()
    assert p.exact_tokens("hi", "vllm/Qwen/Qwen3-8B") == 7
    assert calls[0][1]["model"] == "Qwen/Qwen3-8B"
    assert p.exact_tokens("hi", "plain-8b") == 7
    assert calls[1][1]["model"] == "plain-8b"


# -- translate guards: token counts ride as ints ----------------------------


def test_anthropic_translate_refuses_non_int_token_counts():
    from llmkit.models import translate_anthropic_entry

    base = {"type": "model", "id": "claude-x", "display_name": "X"}
    for key, bad in (("max_input_tokens", "200k"), ("max_tokens", True)):
        entry = {**base, key: bad}
        with pytest.raises(LLMKitMalformedResponseError, match="not an int"):
            translate_anthropic_entry(entry)


def test_gemini_translate_refuses_non_int_token_counts():
    from llmkit.providers.gemini.models import translate_gemini_entry

    for key, bad in (("inputTokenLimit", "1M"),
                     ("outputTokenLimit", 1.5),
                     ("inputTokenLimit", True)):
        with pytest.raises(LLMKitProviderError, match="not an int"):
            translate_gemini_entry({"name": "models/m-x", key: bad})


# -- compute_cost: a datetime.datetime now normalizes -----------------------


def test_compute_cost_takes_a_datetime_now():
    from llmkit import pricing
    from llmkit.model_info import ModelPricing
    from llmkit.model_info_parse import PricingStep

    row = ModelPricing(
        input_per_million=2.0, output_per_million=10.0,
        rate_steps=(PricingStep(
            effective_from="2026-12-08",
            input_per_million=4.0, output_per_million=20.0),),
    )
    usage = {"input_tokens": 500, "output_tokens": 100}
    step_cost = pricing.compute_cost(
        row, usage, now=datetime.datetime(2026, 12, 9, 3, 30))
    assert step_cost is not None
    assert abs(step_cost - (4.0 * 500 + 20.0 * 100) / 1_000_000) < 1e-9
    date_cost = pricing.compute_cost(
        row, usage, now=datetime.date(2026, 12, 9))
    assert abs(date_cost - step_cost) < 1e-12


# -- the error-cap floor: a tiny cap never flips to the tail -----------------


def test_cap_error_message_survives_a_tiny_cap(monkeypatch):
    from llmkit import errors

    monkeypatch.setattr(errors, "MAX_ERROR_MESSAGE_CHARS", 5)
    out = errors._cap_error_message("abcdefghij")
    # Below the marker's own width no kept slice exists: the count
    # renders alone — the message's tail never rides the result.
    assert out == "[truncated 5 chars]"


# -- Gemini parse guards: shape-first at every nesting level -----------------


def test_gemini_function_call_non_object_part_refuses_typed():
    from llmkit.providers.gemini.parse import _part_to_tool_call

    with pytest.raises(LLMKitProviderError, match="not an object"):
        _part_to_tool_call({"functionCall": "nope"}, "gemini")


def test_gemini_usage_metadata_non_object_refuses_typed():
    from llmkit.providers.gemini.parse import _usage_from_metadata

    with pytest.raises(LLMKitProviderError, match="not an object"):
        _usage_from_metadata({"usageMetadata": "junk"}, "gemini")
    assert _usage_from_metadata({}, "gemini") is None
    assert _usage_from_metadata({"usageMetadata": None}, "gemini") is not None


def test_gemini_batch_embed_non_numeric_is_malformed():
    from llmkit.providers.gemini.parse import _parse_embed_response

    with pytest.raises(LLMKitProviderError, match="non-numeric"):
        _parse_embed_response(
            "gemini", "m", {"embeddings": [{"values": [1, "x"]}]})


# -- bench parser: positive ints at parse time -------------------------------


def test_bench_parser_refuses_non_positive_runs_and_parallel():
    from llmkit.cli_bench import add_bench_parser

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    add_bench_parser(sub, lambda p, **k: None)
    for bad in ("0", "-2"):
        with pytest.raises(SystemExit):
            parser.parse_args(["bench", "m1", "--runs", bad])
        with pytest.raises(SystemExit):
            parser.parse_args(["bench", "m1", "--parallel", bad])
    args = parser.parse_args(["bench", "m1", "--runs", "3", "--parallel", "2"])
    assert (args.runs, args.parallel) == (3, 2)


# -- CLI embed count guards: every input lands exactly once ------------------


def test_cmd_embed_refuses_count_mismatch(monkeypatch, capsys):
    from llmkit.cli_commands import run
    from llmkit.cli_helpers.cli_call import EXIT_USAGE_ERROR
    from llmkit.cli_options import EmbedOptions, ProviderOptions

    class FakeClient:
        def embed(self, texts, model=None):
            return [[0.0]]  # one vector for two texts

    monkeypatch.setattr(
        run.cli_client, "resolve_model", lambda *a, **k: "openai/x")
    monkeypatch.setattr(
        run.cli_client, "build_client_tracked", lambda cfg: FakeClient())
    monkeypatch.setattr(
        run.cli_client, "require_capability", lambda *a, **k: True)
    opts = EmbedOptions(
        config=ProviderOptions(model="openai/x"), texts=["a", "b"])
    rc = run.cmd_embed(opts)
    assert rc == EXIT_USAGE_ERROR
    assert "refusing to pair" in capsys.readouterr().err


def test_cmd_embed_images_refuses_count_mismatch(monkeypatch, capsys):
    from llmkit.cli_commands import run
    from llmkit.cli_helpers.cli_call import EXIT_USAGE_ERROR
    from llmkit.cli_options import EmbedImagesOptions, ProviderOptions

    class FakeClient:
        def embed_images(self, images, model=None):
            return [[0.0]]  # one vector for two images

    monkeypatch.setattr(
        run.cli_client, "resolve_model", lambda *a, **k: "openai/x")
    monkeypatch.setattr(
        run.cli_client, "build_client_tracked", lambda cfg: FakeClient())
    monkeypatch.setattr(
        run.cli_client, "require_capability", lambda *a, **k: True)
    monkeypatch.setattr(
        run.cli_client, "read_all_inputs", lambda files, read: ["x", "y"])
    opts = EmbedImagesOptions(
        config=ProviderOptions(model="openai/x"), images=["a.png", "b.png"])
    rc = run.cmd_embed_images(opts)
    assert rc == EXIT_USAGE_ERROR
    assert "refusing to pair" in capsys.readouterr().err


# -- the pump close contract: cleanup never masks the stream failure --------


def test_close_quietly_swallows_close_time_failures(caplog):
    import logging

    from llmkit.retry import _close_quietly

    def gen():
        try:
            yield 1
        finally:
            raise RuntimeError("boom")

    g = gen()
    next(g)
    _close_quietly(g, logging.getLogger("t"), "m", "phase")  # no raise
    assert any("close() raised" in r.getMessage() for r in caplog.records)


def test_aclose_quietly_swallows_close_time_failures(caplog):
    import asyncio
    import logging

    from llmkit.retry import _aclose_quietly

    async def agen():
        try:
            yield 1
        finally:
            raise RuntimeError("boom")

    async def drive():
        g = agen()
        await g.__anext__()
        await _aclose_quietly(g, logging.getLogger("t"), "m", "phase")

    asyncio.run(drive())  # no raise
    assert any("aclose() raised" in r.getMessage() for r in caplog.records)


# -- the finish_reason tables are sealed -------------------------------------


def test_finish_reason_tables_are_sealed():
    from llmkit import finish_reason

    assert finish_reason._TABLES["vllm"] is finish_reason._TABLES["openai"]
    with pytest.raises(TypeError):
        finish_reason._TABLES["new"] = {}
    with pytest.raises(TypeError):
        finish_reason._TABLES["openai"]["x"] = "y"
    assert finish_reason.normalize_finish_reason("vllm", "stop") == "stop"
