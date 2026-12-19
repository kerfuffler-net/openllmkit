"""vLLM provider tests (spec 112).

The OpenAI-wire subclass: registry identity, env resolution (EMPTY
default / loud no-default base_url), the vllm data lookups, the
per-model include_reasoning guard (reasoning_text row field,
fail-closed), the reasoning_content extraction twins (sync +
stream), and the max_model_len discovery overlay.

The sync/stream extraction pair ships in one change (the spec-110
twin-drift rule); these pins assert both sites together.
"""

from __future__ import annotations

from functools import partial as _partial

from llmkit.providers.openai.convert import (
    _build_complete_payload as _oai_build_complete_payload,
    _is_reasoning_model as _oai_is_reasoning_model,
)
from llmkit.providers.openai.profile import VLLM_PROFILE as _VLLM_PROFILE

_build_complete_payload = _partial(_oai_build_complete_payload, profile=_VLLM_PROFILE)
_is_vllm_reasoning_model = _partial(_oai_is_reasoning_model, profile=_VLLM_PROFILE)

from llmkit.request import CompletionRequest
import json
from pathlib import Path

import pytest

from llmkit.errors import LLMKitConfigurationError, LLMKitNotSupportedError, LLMKitProviderError, LLMKitRequestError

DATA = Path(__file__).resolve().parents[1] / "src" / "llmkit" / "data"

# The served id: model rows carry the served spelling verbatim.
MID = "Qwen/Qwen4-35B-A3B-FP8"


@pytest.fixture(autouse=True)
def _clean_vllm_env(monkeypatch):
    """Isolate env resolution for every test in this module."""
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)


# -- registry ---------------------------------------------------------


def test_registry_lists_vllm():
    from llmkit.providers import list_providers

    keys = {e["key"] for e in list_providers()}
    assert "vllm" in keys


def test_build_provider_constructs_vllm():
    from llmkit.providers import build_provider
    from llmkit.providers.vllm import VllmProvider

    p = build_provider("vllm", base_url="http://host:8001", allow_insecure_http=True)
    assert isinstance(p, VllmProvider)
    assert p.provider_key == "vllm"
    assert p.base_url == "http://host:8001"


def test_lazy_registry_import_resolves():
    from llmkit.providers.vllm import VllmProvider

    assert VllmProvider.__name__ == "VllmProvider"


def test_constructor_refuses_unknown_kwargs():
    from llmkit.providers.vllm import VllmProvider

    with pytest.raises(TypeError, match="unexpected keyword"):
        VllmProvider(base_url="http://h:1", bogus=1)


# -- env resolution ---------------------------------------------------


def test_api_key_defaults_to_empty():
    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)
    assert p.api_key == "EMPTY"


def test_api_key_env_and_kwarg_precedence(monkeypatch):
    from llmkit.providers.vllm import VllmProvider

    monkeypatch.setenv("VLLM_API_KEY", "env-tok")
    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)
    assert p.api_key == "env-tok"
    p2 = VllmProvider(base_url="http://h:1", api_key="kwarg-tok",
                      allow_insecure_http=True)
    assert p2.api_key == "kwarg-tok"


def test_base_url_env_and_kwarg_precedence(monkeypatch):
    from llmkit.providers.vllm import VllmProvider

    monkeypatch.setenv("VLLM_BASE_URL", "http://env:8001")
    p = VllmProvider(allow_insecure_http=True)
    assert p.base_url == "http://env:8001"
    p2 = VllmProvider(base_url="http://kwarg:8001", allow_insecure_http=True)
    assert p2.base_url == "http://kwarg:8001"


def test_base_url_no_default_fails_loud_naming_both():
    from llmkit.providers.vllm import VllmProvider

    with pytest.raises(LLMKitConfigurationError, match="VLLM_BASE_URL"):
        VllmProvider()


def test_openai_env_vars_never_cross_the_route(monkeypatch):
    """The vllm identity owns resolution: OPENAI_BASE_URL set while
    VLLM_BASE_URL is not still refuses (no cross-provider fallback)."""
    from llmkit.providers.vllm import VllmProvider

    monkeypatch.setenv("OPENAI_BASE_URL", "http://openai-like:1")
    with pytest.raises(LLMKitConfigurationError):
        VllmProvider()


# -- data lookups -----------------------------------------------------


def test_qwen4_row_resolves_through_consumer_path():
    from llmkit.model_info import get_lookup

    info = get_lookup("vllm").lookup(MID)
    assert info is not None
    assert info.context_window == 1048576
    assert info.max_output_tokens is None
    assert info.capabilities["completion"] is True
    assert info.capabilities["tool_use"] is True
    assert info.capabilities["thinking"] is True
    # A ViT-carrying served checkpoint: the row declares the vision encoder.
    assert info.capabilities["vision"] is True
    # The spec-112 row field: serve-time reasoning-text declaration.
    assert info.raw.get("reasoning_text") is True


def test_vllm_models_json_is_schema_4():
    # The bundled files carry pricing tiers / rate_steps / cache-write
    # data under the current schema version.
    d = json.loads((DATA / "vllm_models.json").read_text())
    assert d["schema_version"] == 4
    assert d["provider"] == "vllm"
    assert any(r["prefix"] == "qwen/qwen4" and r.get("reasoning_model") is True for r in d["families"])


def test_reasoning_rows_vllm_block_exact():
    from llmkit.reasoning import resolve_reasoning

    r = resolve_reasoning("vllm", MID, "off")
    assert r.exact is True
    assert r.native == {"chat_template_kwargs": {"enable_thinking": False}}
    assert r.rung == "bundled-exact"
    r = resolve_reasoning("vllm", MID, "on")
    assert r.native == {
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "low",
        }
    }
    r = resolve_reasoning("vllm", MID, "max")
    assert r.native == {
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "xhigh",
        }
    }


def test_reasoning_effort_vocabulary_refuses_unlisted():
    from llmkit.reasoning import resolve_reasoning

    with pytest.raises(LLMKitRequestError, match="not listed"):
        resolve_reasoning("vllm", MID, {"effort": "medium"})





def test_vllm_prefix_routing():

    assert _is_vllm_reasoning_model(MID) is True
    assert _is_vllm_reasoning_model("Qwen/Qwen4-2b-draft") is True  # boundary "-"
    assert _is_vllm_reasoning_model("some-other-model") is False
    # Boundary check: 'Qwen/Qwen4x' must NOT match prefix 'qwen/qwen4'.
    assert _is_vllm_reasoning_model("Qwen/Qwen4x") is False
    # A sibling Qwen family never routes as a Qwen4 reasoning model.
    assert _is_vllm_reasoning_model("Qwen/Qwen3-8B") is False
    # The lowered form consults through the family row (the lowercased fallback).
    assert _is_vllm_reasoning_model("qwen/qwen4-35b-a3b-fp8") is True


# -- payload ----------------------------------------------------------


def _user_msg(text="hi"):
    from llmkit.messages import Message

    return [Message(role="user", content=text)]


def test_payload_routes_max_completion_tokens_for_qwen4():

    payload = _build_complete_payload(MID, _user_msg())
    assert "max_completion_tokens" in payload
    assert "max_tokens" not in payload


def test_payload_resolves_reasoning_natives():

    payload = _build_complete_payload(
        MID, _user_msg(), reasoning="off"
    )
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    payload_max = _build_complete_payload(
        MID, _user_msg(), reasoning="max"
    )
    assert payload_max["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_effort": "xhigh",
    }
    payload_effort = _build_complete_payload(
        MID, _user_msg(), reasoning={"effort": "high"}
    )
    assert payload_effort["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_effort": "high",
    }


def test_payload_refuses_an_unlisted_effort():
    with pytest.raises(LLMKitRequestError, match="not listed"):
        _build_complete_payload(MID, _user_msg(), reasoning={"effort": "medium"})


def test_payload_refuses_reasoning_on_non_reasoning_model():

    with pytest.raises(LLMKitNotSupportedError, match="not a reasoning model"):
        _build_complete_payload("some-model", _user_msg(), reasoning="on")


def test_payload_sampling_and_dual_cap_refusal():

    payload = _build_complete_payload(
        MID, _user_msg(), options={"temperature": 0.5}
    )
    assert payload["temperature"] == 0.5
    # Per-call input validation.
    with pytest.raises(LLMKitRequestError, match="both"):
        _build_complete_payload(
            MID, _user_msg(),
            options={"max_tokens": 10, "max_completion_tokens": 10},
        )
    # [spec 112]: the vllm wire accepts top_k; the profile forwards
    # it verbatim where the shared openai set would refuse it.
    assert _build_complete_payload(
        MID, _user_msg(), options={"top_k": 5}
    )["top_k"] == 5


# -- the include_reasoning guard --------------------------------------


def test_guard_accepts_declared_row():
    from llmkit.providers.vllm.convert import _check_include_reasoning

    _check_include_reasoning(MID, True)


def test_guard_refuses_a_lowercased_unresolvable_form():
    """The consult matches the served spelling; a lowercased id that
    resolves to no reasoning_text row refuses loud."""
    from llmkit.providers.vllm.convert import _check_include_reasoning

    with pytest.raises(LLMKitNotSupportedError):
        _check_include_reasoning("qwen/qwen4-35b-a3b-fp8", True)


def test_guard_passes_none_and_false_always():
    from llmkit.providers.vllm.convert import _check_include_reasoning

    _check_include_reasoning(MID, None)
    _check_include_reasoning(MID, False)
    _check_include_reasoning("unknown-model", None)
    _check_include_reasoning("unknown-model", False)


def test_guard_refuses_undeclared_model_teaching_the_fix():
    from llmkit.providers.vllm.convert import _check_include_reasoning

    with pytest.raises(LLMKitNotSupportedError) as exc:
        _check_include_reasoning("unknown-model", True)
    msg = str(exc.value)
    assert "reasoning_text" in msg
    assert "--reasoning-parser" in msg


def test_guard_strips_vllm_prefix():
    from llmkit.providers.vllm.convert import _check_include_reasoning

    _check_include_reasoning("vllm/" + MID, True)


# -- extraction twins --------------------------------------------------


def test_sync_extraction_surfaces_reasoning_content():
    from llmkit.providers.vllm.convert import _vllm_response_to_chat

    data = {
        "choices": [{
            "message": {
                "content": "391",
                "reasoning_content": "17*23 = 391. Need final number.",
            },
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    resp = _vllm_response_to_chat("vllm", MID, data)
    assert resp.text == "391"
    assert resp.reasoning == "17*23 = 391. Need final number."
    assert resp.finish_reason == "stop"
    assert resp.provider == "vllm"


def test_sync_extraction_engine_spelling_reasoning_field():
    """The qwen4 engine parser emits ``reasoning`` (live-probed on
    the qwen4 serve); deepseek-style parsers emit
    the doc-standard ``reasoning_content``. Both spellings surface;
    the engine field is read first."""
    from llmkit.providers.vllm.convert import _vllm_response_to_chat

    engine = {
        "choices": [{
            "message": {
                "content": "391",
                "reasoning": "17*23 = 391. Need final number.",
            },
            "finish_reason": "stop",
        }],
    }
    resp = _vllm_response_to_chat("vllm", MID, engine)
    assert resp.reasoning == "17*23 = 391. Need final number."

    docstd = {
        "choices": [{
            "message": {
                "content": "391",
                "reasoning_content": "doc-standard shape",
            },
            "finish_reason": "stop",
        }],
    }
    resp2 = _vllm_response_to_chat("vllm", MID, docstd)
    assert resp2.reasoning == "doc-standard shape"


def test_sync_extraction_honest_none_when_absent():
    from llmkit.providers.vllm.convert import _vllm_response_to_chat

    data = {
        "choices": [{
            "message": {"content": "391"},
            "finish_reason": "stop",
        }],
    }
    resp = _vllm_response_to_chat("vllm", MID, data)
    assert resp.text == "391"
    assert resp.reasoning is None


def test_strip_law_false_strips_even_with_text():
    from llmkit.provider import _apply_include_reasoning
    from llmkit.providers.vllm.convert import _vllm_response_to_chat

    data = {
        "choices": [{
            "message": {
                "content": "391",
                "reasoning_content": "deliberation",
            },
            "finish_reason": "stop",
        }],
    }
    resp = _vllm_response_to_chat("vllm", MID, data)
    stripped = _apply_include_reasoning(resp, False)
    assert stripped.reasoning is None
    # The strip is copy-once: the caller's own reference keeps its face.
    assert resp.reasoning == "deliberation"
    # None never strips.
    resp2 = _vllm_response_to_chat("vllm", MID, data)
    kept = _apply_include_reasoning(resp2, None)
    assert kept.reasoning == "deliberation"
    assert kept is resp2
    assert resp2.reasoning == "deliberation"


def _stream_chunks(lines, include_reasoning, declared=True):
    from llmkit.providers.openai.sse import _new_openai_stream_state
    from llmkit.providers.openai.sse import _openai_stream_step as _vllm_stream_step
    from llmkit.providers.openai.profile import VLLM_PROFILE
    from llmkit.stream_pump import SSEState, _process_sse_line

    state = _new_openai_stream_state("vllm")
    sse_state = SSEState()
    out = []
    for line in [sep for raw in lines for sep in (raw, "")]:
        for event in _process_sse_line(sse_state, line, "vllm"):
            out.extend(_vllm_stream_step(
                event, state=state, partialjson_module=None, profile=VLLM_PROFILE,
                provider_key="vllm", include_reasoning=include_reasoning,
                reasoning_declared=declared,
            ))
    return out


def test_stream_twin_strip_law_consistent_with_sync():
    """The strip law, twin-consistent:
    None NEVER strips (the old truthiness gate silently dropped
    reasoning the sync twin returned); False always strips."""
    delta = ('data: {"choices": [{"delta": {"content": "tok1", '
             '"reasoning_content": "think1"}, "finish_reason": null}]}')
    chunks = _stream_chunks([delta], include_reasoning=True)
    assert len(chunks) == 1
    assert chunks[0].text == "tok1"
    assert chunks[0].reasoning == "think1"
    # None surfaces -- twin-consistent with the sync path.
    chunks2 = _stream_chunks([delta], include_reasoning=None)
    assert len(chunks2) == 1
    assert chunks2[0].text == "tok1"
    assert chunks2[0].reasoning == "think1"
    # False strips, even with text on the wire.
    chunks3 = _stream_chunks([delta], include_reasoning=False)
    assert len(chunks3) == 1
    assert chunks3[0].text == "tok1"
    assert chunks3[0].reasoning is None


def test_stream_twin_engine_spelling_reasoning_field():
    """Stream delta engine spelling: ``reasoning`` (live-probed
    the delta carried {'reasoning': 'We'} token-by-token).
    Both spellings yield; engine first."""
    engine_line = ('data: {"choices": [{"delta": {"content": "tok1", '
                   '"reasoning": "think1"}, "finish_reason": null}]}')
    chunks = _stream_chunks([engine_line], include_reasoning=True)
    assert len(chunks) == 1
    assert chunks[0].text == "tok1"
    assert chunks[0].reasoning == "think1"


def test_stream_twin_finish_and_done():
    delta = 'data: {"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]}'
    chunks = _stream_chunks([delta, "data: [DONE]"], include_reasoning=True)
    final = chunks[-1]
    assert final.final is True
    assert final.finish_reason == "stop"
    assert final.tool_calls == []


def test_stream_twin_finish_reason_via_vllm_table():
    """A vllm-streamed length finish normalizes through the vllm
    table (the table mirrors openai's by design, spec 112)."""
    delta = 'data: {"choices": [{"delta": {}, "finish_reason": "length"}]}'
    chunks = _stream_chunks([delta, "data: [DONE]"], include_reasoning=None)
    assert chunks[-1].finish_reason == "length"


def test_stream_twin_usage_on_final_chunk():
    delta = ('data: {"choices": [{"delta": {"content": "x"}, '
             '"finish_reason": "stop"}], "usage": {"prompt_tokens": 5, '
             '"completion_tokens": 3}}')
    chunks = _stream_chunks([delta, "data: [DONE]"], include_reasoning=None)
    assert chunks[-1].usage is not None
    assert chunks[-1].usage["input_tokens"] == 5
    assert chunks[-1].usage["output_tokens"] == 3


def test_stream_twin_skips_preamble_and_empty():
    assert _stream_chunks(["", ": keepalive"], include_reasoning=True) == []


# -- fail-closed extraction -------------------------------------------


def test_sync_extraction_fail_closed_for_undeclared_model():
    """The extraction path enforces the same reasoning_text
    declaration as the request guard: an unknown model never
    surfaces reasoning text regardless of what the server sent."""
    from llmkit.providers.vllm.convert import _vllm_response_to_chat

    data = {
        "choices": [{
            "message": {"content": "x", "reasoning": "secret deliberation"},
            "finish_reason": "stop",
        }],
    }
    resp = _vllm_response_to_chat("vllm", "unknown-model", data)
    assert resp.reasoning is None
    resp2 = _vllm_response_to_chat("vllm", MID, data)
    assert resp2.reasoning == "secret deliberation"


def test_stream_twin_fail_closed_for_undeclared_model():
    delta = ('data: {"choices": [{"delta": {"content": "tok1", '
             '"reasoning": "think1"}, "finish_reason": null}]}')
    chunks = _stream_chunks([delta], include_reasoning=True, declared=False)
    assert len(chunks) == 1
    assert chunks[0].text == "tok1"
    assert chunks[0].reasoning is None


def test_stream_step_requires_declared_kwarg():
    """Fail-closed by default: forgetting the declaration surfaces no
    reasoning (one shared step; the default is False)."""
    from llmkit.providers.openai.sse import _new_openai_stream_state
    from llmkit.providers.openai.sse import _openai_stream_step as _vllm_stream_step
    from llmkit.providers.openai.profile import VLLM_PROFILE
    from llmkit.stream_pump import SSEState, _process_sse_line

    state = _new_openai_stream_state("vllm")
    import inspect
    assert inspect.signature(_vllm_stream_step).parameters["reasoning_declared"].default is False
    sse_state = SSEState()
    event = None
    for sse_line in (
        'data: {"choices": [{"delta": {"reasoning": "think"}}]}',
        "",
    ):
        for ev in _process_sse_line(sse_state, sse_line, "vllm"):
            event = ev
    out = list(_vllm_stream_step(
        event, state=state, partialjson_module=None, profile=VLLM_PROFILE,
        provider_key="vllm", include_reasoning=True,
    ))
    assert all(c.reasoning is None for c in out)


# -- prefix routing -----------------------------------------


def test_prefix_routing_strips_vllm_prefix():
    """The routing and the guard strip the route prefix identically:
    a prefixed id routes to max_completion_tokens and resolves
    reasoning natives exactly like the bare id."""

    assert _is_vllm_reasoning_model("vllm/" + MID) is True
    payload = _build_complete_payload(
        "vllm/" + MID, _user_msg(), reasoning="off"
    )
    assert "max_completion_tokens" in payload
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


# -- wrapper-level pins ---------------------------------


def _make_provider():
    from llmkit.providers.vllm import VllmProvider

    return VllmProvider(base_url="http://h:1", allow_insecure_http=True)


_WIRE_DATA = {
    "choices": [{
        "message": {"content": "391", "reasoning": "deliberation"},
        "finish_reason": "stop",
    }],
}


def test_complete_wrapper_guard_and_strip_law(monkeypatch):
    p = _make_provider()

    # Guard refuses before the wire (undeclared + True).
    with pytest.raises(LLMKitNotSupportedError):
        p.complete(CompletionRequest("unknown-model", _user_msg(), include_reasoning=True))

    # Strip law through the wrapper: False strips even with text.
    parsed = None

    def fake_do_complete(model, messages, **kw):
        nonlocal parsed
        parsed = kw["parse_response"](p.provider_key, model, dict(_WIRE_DATA))
        return parsed

    monkeypatch.setattr(p, "_do_complete", fake_do_complete)
    resp = p.complete(CompletionRequest(MID, _user_msg(), include_reasoning=False))
    assert resp.text == "391"
    assert resp.reasoning is None
    resp2 = p.complete(CompletionRequest(MID, _user_msg(), include_reasoning=None))
    assert resp2.reasoning == "deliberation"


def test_stream_wrappers_guard_refuses_undeclared():
    import asyncio

    p = _make_provider()
    # Sync wrapper: guard raises before any transport use.
    with pytest.raises(LLMKitNotSupportedError):
        list(p.complete_stream(
            CompletionRequest("unknown-model", _user_msg(), include_reasoning=True),
        ))
    # Async wrapper: same guard, proven by driving the generator.
    async def _consume():
        async for _ in p.acomplete_stream(
            CompletionRequest("unknown-model", _user_msg(), include_reasoning=True),
        ):
            pass

    with pytest.raises(LLMKitNotSupportedError):
        asyncio.run(_consume())


def test_acomplete_wrapper_guard_and_strip_law():
    import asyncio
    from types import SimpleNamespace

    p = _make_provider()

    class _FakeTransport:
        async def apost(self, url, json=None, headers=None):
            return SimpleNamespace(status_code=200)

        def parse_json(self, resp):
            return dict(_WIRE_DATA)

    p._transport = _FakeTransport()

    async def _call(**kw):
        return await p.acomplete(CompletionRequest(MID, _user_msg(), **kw))

    resp = asyncio.run(_call(include_reasoning=None))
    assert resp.text == "391"
    assert resp.reasoning == "deliberation"  # None never strips
    resp2 = asyncio.run(_call(include_reasoning=False))
    assert resp2.reasoning is None  # False strips
    # Guard refuses before the wire.
    with pytest.raises(LLMKitNotSupportedError):
        asyncio.run(p.acomplete(
            CompletionRequest("unknown-model", _user_msg(), include_reasoning=True),
        ))


def test_constructor_refuses_openai_only_organization():
    """organization is an OpenAI-wire header concept; the vllm route
    owns its identity (refuse, never forward)."""
    with pytest.raises(TypeError, match="organization"):
        _make_provider().__class__(base_url="http://h:1", organization="o-1", allow_insecure_http=True)


# -- parser strictness --------------------------------


def _parse_vllm_file(raw):
    from llmkit.model_read import _parse_file

    return _parse_file(raw, "vllm")


def test_parser_rejects_unknown_capability_key():
    bad = {
        "schema_version": 4, "provider": "vllm",
        "defaults": {"completion": True},
        "models": {"m": {"capabilities": {"visionn": True}}},
    }
    with pytest.raises(ValueError, match="visionn"):
        _parse_vllm_file(bad)


def test_parser_rejects_unknown_defaults_key():
    bad = {
        "schema_version": 4, "provider": "vllm",
        "defaults": {"tool_usee": True},
        "models": {},
    }
    with pytest.raises(ValueError, match="tool_usee"):
        _parse_vllm_file(bad)


def test_parser_rejects_provider_mismatch():
    bad = {
        "schema_version": 4, "provider": "openai",
        "defaults": {"completion": True}, "models": {},
    }
    with pytest.raises(ValueError, match="declares provider"):
        _parse_vllm_file(bad)


def test_parser_rejects_non_int_schema_version():
    bad = {
        "schema_version": "2", "provider": "vllm",
        "defaults": {"completion": True}, "models": {},
    }
    with pytest.raises(ValueError, match="schema_version"):
        _parse_vllm_file(bad)


def test_parser_propagates_row_source_provenance():
    good = {
        "schema_version": 4, "provider": "vllm",
        "defaults": {"completion": True},
        "models": {"m": {"source": "house probes 2026-10-23"}},
    }
    parsed = _parse_vllm_file(good)
    info = parsed[0]["m"]
    from llmkit.model_info_parse import SOURCE_BUNDLED_ROW
    # The vocabulary stamp is the field; the row's own citation
    # prose stays in raw (the two-slot source contract).
    assert info.source == SOURCE_BUNDLED_ROW
    assert info.raw["source"] == "house probes 2026-10-23"


def test_to_dict_carries_provenance_fields():
    from llmkit.model_info_parse import ModelInfo

    info = ModelInfo(id="m", provider="vllm", source="live",
                     fetched_at="2026-10-23")
    d = info.to_dict()
    assert d["source"] == "live"
    assert d["fetched_at"] == "2026-10-23"


# -- discovery translate -----------------------------------------------


def test_translate_stays_bundle_faithful_no_hidden_vllm_conditional():
    """The claims ladder lives at the PROVIDER seam, not the shared
    translate: translate_openai_entry is the openai-shape translator
    (openai payloads never carry max_model_len) and stays
    bundle-faithful for any provider key -- a hidden vllm
    conditional in shared code would be the dual-behavior shape
    spec 112 rejects. The overlay itself is pinned by
    test_list_models_full_overlays_max_model_len."""
    from llmkit.models import translate_openai_entry

    entry = {"id": MID, "max_model_len": 131072}
    from llmkit.model_resolve import compose
    info = compose("vllm", entry["id"], translate_openai_entry(entry, provider_key="vllm"))
    # Bundle truth from the vllm row: the API field is not the
    # translate's business.
    assert info.context_window == 1048576
    assert info.max_output_tokens is None
    assert info.capabilities["tool_use"] is True
    assert info.display_name == "Qwen4 35B A3B FP8"

    entry_no_len = {"id": MID}
    info2 = compose("vllm", entry_no_len["id"], translate_openai_entry(entry_no_len, provider_key="vllm"))
    assert info2.context_window == 1048576  # bundled value stands


def test_list_models_full_overlays_max_model_len(monkeypatch):
    """The provider-level translate: the API entry's max_model_len
    reaches ModelInfo.context_window through list_models_full."""
    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)

    class FakeTransport:
        def get(self, url, headers=None):
            class R:
                status_code = 200

                def json(self):
                    return {"data": [
                        {"id": MID, "max_model_len": 262144},
                        {"id": "bare-model"},
                    ]}
            return R()

        @staticmethod
        def parse_json(resp):
            return resp.json()

    p._transport = FakeTransport()
    infos = p.list_models_full()
    by_id = {i.id: i for i in infos}
    assert by_id[MID].context_window == 262144
    assert by_id["bare-model"].context_window is None


# -- finish reason table -----------------------------------------------


def test_vllm_finish_reason_table_registered():
    from llmkit.finish_reason import normalize_finish_reason

    assert normalize_finish_reason("vllm", "stop") == "stop"
    assert normalize_finish_reason("vllm", "length") == "length"
    assert normalize_finish_reason("vllm", "tool_calls") == "tool_calls"
    with pytest.raises(LLMKitProviderError, match="vllm"):
        normalize_finish_reason("vllm", "mystery_reason")

def test_fetched_at_rides_full_iso_utc(monkeypatch):
    """vllm-sourced row stamps carry the full UTC ISO 8601 form (the
    compose()/resolve() convention), not a local date string."""
    from datetime import datetime as _dt, timedelta as _td

    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)

    class FakeTransport:
        def get(self, url, headers=None):
            class R:
                status_code = 200

                def json(self):
                    return {"data": [
                        {"id": MID, "max_model_len": 262144},
                    ]}

            return R()

        @staticmethod
        def parse_json(resp):
            return resp.json()

    p._transport = FakeTransport()
    infos = p.list_models_full()
    stamp = infos[0].fetched_at
    assert stamp is not None
    parsed = _dt.fromisoformat(stamp)
    assert parsed.tzinfo is not None, "stamp must carry the zone"
    assert parsed.utcoffset() == _td(0), "stamp must be UTC"


def test_list_models_full_hands_out_private_copies():
    """The listing face obeys the private-copy law: repeated calls
    do not share cache instances, and mutating a returned row cannot
    poison the next caller's view (vllm rides the base listings
    helper's per-row copies)."""
    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)

    class FakeTransport:
        def get(self, url, headers=None):
            class R:
                status_code = 200

                def json(self):
                    return {"data": [
                        {"id": MID, "max_model_len": 262144},
                    ]}

            return R()

        @staticmethod
        def parse_json(resp):
            return resp.json()

    p._transport = FakeTransport()
    first = p.list_models_full()
    first[0].capabilities["poison"] = True
    first[0].raw["poison"] = True
    second = p.list_models_full()
    assert second[0].capabilities.get("poison") is None
    assert "poison" not in (second[0].raw or {})
    assert second[0].id == MID


def test_vllm_listing_malformed_body_raises_typed_error():
    """A 200 whose top level is not a JSON object raises the
    transport's typed error ("Expected a JSON object response"),
    never a raw AttributeError from the dict reads (the transport
    contract owns the listing top-level shape)."""
    from unittest.mock import MagicMock

    from llmkit.providers import build_provider

    p = build_provider("vllm", base_url="http://127.0.0.1:8001")
    p._transport._client = MagicMock()
    p._transport._client.get.return_value = MagicMock(
        status_code=200,
        text='[1, 2, 3]',
        content=b'[1, 2, 3]',
        json=lambda: [1, 2, 3],
    )
    with pytest.raises(
        LLMKitProviderError, match="Expected a JSON object response"
    ):
        p.list_models_full()


# -- exact_tokens: the server's own tokenize tier ([spec 112]) ----------


def test_exact_tokens_counts_with_the_server_tokenizer():
    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)

    calls: list[tuple[str, dict]] = []

    class FakeTransport:
        def post(self, url, json=None, headers=None):
            calls.append((url, json))

            class R:
                status_code = 200

                def json(self):
                    return {"count": 42, "max_model_len": 524288}

            return R()

        @staticmethod
        def parse_json(resp):
            return resp.json()

    p._transport = FakeTransport()
    n = p.exact_tokens("seventeen times twenty-three", MID)
    assert n == 42
    url, body = calls[0]
    assert url == "http://h:1/tokenize"
    assert body == {"prompt": "seventeen times twenty-three",
                    "model": MID,
                    "add_special_tokens": False}


def test_exact_tokens_requires_a_model():
    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)
    with pytest.raises(LLMKitConfigurationError, match="requires model="):
        p.exact_tokens("some text")


def test_exact_tokens_refuses_non_string_typed():
    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)
    with pytest.raises(LLMKitRequestError):
        p.exact_tokens(123)


def test_exact_tokens_refuses_a_non_count_payload():
    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)

    class FakeTransport:
        def post(self, url, json=None, headers=None):
            class R:
                status_code = 200

                def json(self):
                    return {"count": True, "max_model_len": 8192}

            return R()

        @staticmethod
        def parse_json(resp):
            return resp.json()

    p._transport = FakeTransport()
    with pytest.raises(LLMKitProviderError, match="not a usable token count"):
        p.exact_tokens("hi", MID)


def test_exact_tokens_sends_the_model_id_verbatim():
    """HF org-slash ids (e.g. Qwen/Qwen3-8B) are valid served ids:
    the chat wire carries the model id verbatim and the tier must
    not mangle it (the count is the server's, for the named model)."""
    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)

    calls: list[tuple[str, dict]] = []

    class FakeTransport:
        def post(self, url, json=None, headers=None):
            calls.append((url, json))

            class R:
                status_code = 200

                def json(self):
                    return {"count": 7, "max_model_len": 32768}

            return R()

        @staticmethod
        def parse_json(resp):
            return resp.json()

    p._transport = FakeTransport()
    p.exact_tokens("hi", "Qwen/Qwen3-8B")
    assert calls[0][1]["model"] == "Qwen/Qwen3-8B"


def test_exact_tokens_http_error_maps_typed():
    """[spec 112] tier: a server 4xx rides the inherited typed
    mapping (the all-other-statuses bucket), never a raw
    transport error."""
    from llmkit.providers.vllm import VllmProvider

    p = VllmProvider(base_url="http://h:1", allow_insecure_http=True)

    class FakeTransport:
        def post(self, url, json=None, headers=None):
            class R:
                status_code = 404

                def json(self):
                    return {"error": {"message": "Model not found"}}

            return R()

        @staticmethod
        def parse_json(resp):
            return resp.json()

    p._transport = FakeTransport()
    with pytest.raises(LLMKitProviderError):
        p.exact_tokens("hi", MID)
