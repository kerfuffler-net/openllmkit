"""Tests for ``MockLLMProvider`` (the test double in ``llmkit.providers.mock``).

CallRecord dataclass, 6 mock models, default deterministic
mode, async support, error simulation.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import pytest

from llmkit import Message, Role, ToolCall
from llmkit.errors import LLMKitAuthError, LLMKitRateLimitError
from llmkit.model_info import ModelInfo
from llmkit.types import ChatResponse, StreamChunk
from llmkit.providers.mock import CallRecord, MockLLMProvider


# -- CallRecord ----------------------------------------------------------


class TestCallRecord:
    def test_call_record_fields_accessible_by_name(self):
        rec = CallRecord(method="complete", model="helmsman", messages=[])
        assert rec.method == "complete"
        assert rec.model == "helmsman"
        assert rec.messages == []
        assert rec.options is None
        assert rec.texts is None


# -- Mock models ---------------------------------------------------------


class TestMockModels:
    def test_list_models_names_all_rows(self):
        mock = MockLLMProvider()
        models = mock.list_models()
        assert models == [
            "helmsman", "navigator", "lookout", "compass", "canvas", "sketch"
        ]

    def test_list_models_full_returns_all_model_infos(self):
        mock = MockLLMProvider()
        infos = mock.list_models_full()
        assert len(infos) == 6
        assert all(isinstance(i, ModelInfo) for i in infos)

    def test_helmsman_capabilities(self):
        mock = MockLLMProvider()
        infos = {i.id: i for i in mock.list_models_full()}
        h = infos["helmsman"]
        assert h.context_window == 128_000
        assert h.max_output_tokens == 8192
        assert h.capabilities["completion"] is True
        assert h.capabilities["vision"] is True
        assert h.capabilities["tool_use"] is True
        assert h.capabilities["structured_output"] is True
        assert h.capabilities["embedding"] is False

    def test_navigator_capabilities(self):
        mock = MockLLMProvider()
        infos = {i.id: i for i in mock.list_models_full()}
        n = infos["navigator"]
        assert n.context_window == 200_000
        assert n.capabilities["thinking"] is True
        assert n.capabilities["vision"] is False

    def test_lookout_capabilities(self):
        mock = MockLLMProvider()
        infos = {i.id: i for i in mock.list_models_full()}
        l = infos["lookout"]
        assert l.context_window == 128_000
        assert l.max_output_tokens == 4096
        assert l.capabilities["completion"] is True
        assert l.capabilities["tool_use"] is True
        assert l.capabilities["vision"] is False

    def test_compass_is_embedding_only(self):
        mock = MockLLMProvider()
        infos = {i.id: i for i in mock.list_models_full()}
        c = infos["compass"]
        assert c.capabilities["embedding"] is True
        assert c.capabilities["completion"] is False
        assert c.context_window is None

    def test_list_models_records_call(self):
        mock = MockLLMProvider()
        mock.list_models()
        assert mock.calls[-1].method == "list_models"

    def test_list_models_full_records_call(self):
        mock = MockLLMProvider()
        mock.list_models_full()
        assert mock.calls[-1].method == "list_models_full"


# -- Default deterministic mode ------------------------------------------


class TestDefaultComplete:
    def test_default_complete_includes_model_name(self):
        mock = MockLLMProvider()
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hello world")]))
        assert "helmsman" in resp.text
        assert "hello world"[:50] in resp.text
        assert resp.model == "helmsman"
        assert resp.provider == "mock"
        assert resp.finish_reason == "stop"

    def test_default_complete_truncates_long_prompt(self):
        mock = MockLLMProvider()
        long_prompt = "x" * 200
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, long_prompt)]))
        # Only first 50 chars of prompt in the response.
        assert "x" * 50 in resp.text
        assert "x" * 51 not in resp.text

    def test_default_complete_usage(self):
        mock = MockLLMProvider()
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hello")]))
        assert resp.usage is not None
        assert "input_tokens" in resp.usage
        assert "output_tokens" in resp.usage

    def test_default_complete_no_text_fallback(self):
        mock = MockLLMProvider()
        # Image-only message — no text content.
        from llmkit import ImageBlock
        msg = Message(Role.USER, [ImageBlock(data=b"fake", media_type="image/png")])
        resp = mock.complete(CompletionRequest("helmsman", [msg]))
        assert "(no text)" in resp.text

    def test_default_complete_records_call(self):
        mock = MockLLMProvider()
        mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        call = mock.calls[-1]
        assert call.method == "complete"
        assert call.model == "helmsman"
        assert call.messages is not None
        assert len(call.messages) == 1


class TestDefaultStream:
    def test_default_stream_yields_three_chunks(self):
        mock = MockLLMProvider()
        chunks = list(mock.complete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")])))
        assert len(chunks) == 3
        assert chunks[0].text == "Mock "
        assert chunks[1].text == "response "
        assert "helmsman" in chunks[2].text
        assert chunks[2].finish_reason == "stop"

    def test_default_stream_records_call(self):
        mock = MockLLMProvider()
        list(mock.complete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")])))
        call = mock.calls[-1]
        assert call.method == "complete_stream"
        assert call.model == "helmsman"


class TestDefaultEmbed:
    def test_default_embed_deterministic(self):
        mock = MockLLMProvider(embed_dim=8)
        out = mock.embed("compass", ["alpha", "beta"])
        assert len(out) == 2
        assert len(out[0]) == 8
        # Same input -> same vector.
        out2 = mock.embed("compass", ["alpha"])
        assert out2[0] == out[0]

    def test_default_embed_records_call(self):
        mock = MockLLMProvider()
        mock.embed("compass", ["hello"])
        call = mock.calls[-1]
        assert call.method == "embed"
        assert call.model == "compass"
        assert call.texts == ["hello"]


# -- Scripted mode -------------------------------------------------------


class TestScriptedComplete:
    def test_canned_complete_as_dataclass(self):
        canned = ChatResponse(text="canned", model="helmsman")
        mock = MockLLMProvider(responses={"complete": canned})
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert resp.text == "canned"
        assert resp.model == "helmsman"

    def test_canned_complete_as_dict(self):
        mock = MockLLMProvider(
            responses={"complete": {"text": "d", "model": "helmsman", "usage": {"input_tokens": 1}}}
        )
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert resp.text == "d"
        assert resp.usage == {"input_tokens": 1, "output_tokens": None, "cached_input_tokens": None, "cache_creation_input_tokens": None, "reasoning_tokens": None}

    def test_canned_complete_dict_preserves_tool_calls(self):
        mock = MockLLMProvider(
            responses={"complete": {
                "text": "ok",
                "finish_reason": "tool_calls",
                "tool_calls": [ToolCall(id="t1", name="ping", arguments={})],
            }},
        )
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert resp.finish_reason == "tool_calls"
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "ping"


class TestScriptedStream:
    def test_canned_stream_chunks(self):
        chunks = [
            StreamChunk(text="a", raw={}),
            StreamChunk(text="b", raw={}, finish_reason="stop"),
        ]
        mock = MockLLMProvider(responses={"complete_stream": chunks})
        out = list(mock.complete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")])))
        assert out == chunks


class TestScriptedEmbed:
    def test_canned_embed(self):
        mock = MockLLMProvider(responses={"embed": [[0.1, 0.2], [0.3, 0.4]]})
        out = mock.embed("compass", ["a", "b"])
        assert out == [[0.1, 0.2], [0.3, 0.4]]


class TestScriptedListModels:
    def test_canned_list_models(self):
        mock = MockLLMProvider(responses={"list_models": ["custom-1", "custom-2"]})
        assert mock.list_models() == ["custom-1", "custom-2"]


# -- Error simulation ----------------------------------------------------


class TestFailNext:
    def test_fail_next_raises_once(self):
        mock = MockLLMProvider()
        mock.fail_next(LLMKitAuthError("mock", 401, "bad key"))
        with pytest.raises(LLMKitAuthError, match="bad key"):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        # Subsequent call is normal.
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert "helmsman" in resp.text

    def test_fail_next_works_on_embed(self):
        mock = MockLLMProvider()
        mock.fail_next(LLMKitRateLimitError("mock", 429, "slow down"))
        with pytest.raises(LLMKitRateLimitError, match="slow down"):
            mock.embed("compass", ["hello"])
        # Subsequent call is normal.
        out = mock.embed("compass", ["hello"])
        assert len(out) == 1

    def test_fail_next_works_on_list_models(self):
        mock = MockLLMProvider()
        mock.fail_next(RuntimeError("oops"))
        with pytest.raises(RuntimeError, match="oops"):
            mock.list_models()
        # Subsequent call is normal.
        assert mock.list_models() == [
            "helmsman", "navigator", "lookout", "compass", "canvas", "sketch"
        ]


class TestResponsesException:
    def test_responses_exception_raises_persistently(self):
        mock = MockLLMProvider(responses={"complete": LLMKitRateLimitError("mock", 429, "slow down")})
        with pytest.raises(LLMKitRateLimitError, match="slow down"):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        # Still raises on second call.
        with pytest.raises(LLMKitRateLimitError, match="slow down"):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))

    def test_fail_next_takes_precedence(self):
        mock = MockLLMProvider(responses={"complete": LLMKitRateLimitError("mock", 429, "persistent")})
        mock.fail_next(LLMKitAuthError("mock", 401, "one-shot"))
        # fail_next fires first.
        with pytest.raises(LLMKitAuthError, match="one-shot"):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        # Now the responses exception fires.
        with pytest.raises(LLMKitRateLimitError, match="persistent"):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))


# -- Async support -------------------------------------------------------


class TestAsyncComplete:
    @pytest.mark.asyncio
    async def test_async_complete_returns_same_as_sync(self):
        mock = MockLLMProvider()
        resp = await mock.acomplete(CompletionRequest("helmsman", [Message(Role.USER, "hello")]))
        assert "helmsman" in resp.text
        assert resp.model == "helmsman"

    @pytest.mark.asyncio
    async def test_async_complete_records_call(self):
        mock = MockLLMProvider()
        await mock.acomplete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert mock.calls[-1].method == "acomplete"

    @pytest.mark.asyncio
    async def test_async_complete_scripted(self):
        canned = ChatResponse(text="async canned", model="helmsman")
        mock = MockLLMProvider(responses={"complete": canned})
        resp = await mock.acomplete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert resp.text == "async canned"


class TestAsyncStream:
    @pytest.mark.asyncio
    async def test_async_stream_yields_same_chunks(self):
        mock = MockLLMProvider()
        chunks = []
        async for chunk in mock.acomplete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")])):
            chunks.append(chunk)
        assert len(chunks) == 3
        assert chunks[-1].finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_async_stream_records_call(self):
        mock = MockLLMProvider()
        async for _ in mock.acomplete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")])):
            pass
        assert mock.calls[-1].method == "acomplete_stream"


class TestAsyncEmbed:
    @pytest.mark.asyncio
    async def test_async_embed_returns_same_vectors(self):
        mock = MockLLMProvider(embed_dim=4)
        out = await mock.aembed("compass", ["hello"])
        assert len(out) == 1
        assert len(out[0]) == 4

    @pytest.mark.asyncio
    async def test_async_embed_records_call(self):
        mock = MockLLMProvider()
        await mock.aembed("compass", ["hello"])
        assert mock.calls[-1].method == "aembed"


# -- Close ---------------------------------------------------------------


class TestClose:
    def test_close_records_call(self):
        mock = MockLLMProvider()
        mock.close()
        assert mock.calls[-1].method == "close"


# -- Format schema passthrough -------------------------------------------


class TestFormatSchema:
    def test_format_schema_passed_through(self):
        mock = MockLLMProvider()
        schema = {"type": "object"}
        mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "x")], format_schema=schema))
        call = mock.calls[-1]
        assert call.method == "complete"
        assert call.format_schema == schema


# -- responses["embed"] side-channel law ------------------------------------


def test_empty_embed_does_not_stage_side_channel():
    """An empty embed consumes nothing: the callable's shot is
    never staged for zero texts, so a later non-callable embed
    cannot serve stale vectors."""
    mock = MockLLMProvider()
    mock.responses["embed"] = lambda model, texts: [[9.0, 9.0]]
    assert mock.embed("helmsman", []) == []
    assert not mock._call_result
    mock.responses.pop("embed")
    out = mock.embed("helmsman", ["x"])
    assert out != [[9.0, 9.0]]  # default vectors, not the stale shot


def test_embed_side_channel_still_rides_one_shot():
    """The law itself is unchanged for non-empty calls: the
    callable's list rides the transport one-shot and the callable
    stays scripted for later calls."""
    mock = MockLLMProvider()
    mock.responses["embed"] = lambda model, texts: [[7.0, 7.0], [7.0, 7.0]]
    assert mock.embed("helmsman", ["a", "b"]) == [[7.0, 7.0], [7.0, 7.0]]
    assert not mock._call_result  # the transport consumed the shot
    assert mock.embed("helmsman", ["a", "b"]) == [[7.0, 7.0], [7.0, 7.0]]


@pytest.mark.asyncio
async def test_acomplete_model_shows_up_in_list_models():
    """The async twins record their own method names; the
    synthesized list treats them as the same operation."""
    mock = MockLLMProvider()
    await mock.acomplete(CompletionRequest("async-only", [Message(Role.USER, "hi")]))
    assert "async-only" in mock.list_models()


def test_fail_next_n_fires_n_times_then_normal():
    """Multi-shot error simulation: fail_next_n(n=2) raises twice,
    then normal operation resumes."""
    mock = MockLLMProvider()
    mock.fail_next_n(LLMKitRateLimitError("mock", 429, "slow down"), 2)
    for _ in range(2):
        with pytest.raises(LLMKitRateLimitError):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
    resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
    assert resp.model == "helmsman"


def test_fail_next_n_traceback_chain_does_not_grow():
    """Multi-shot raises keep one propagation path each: the error's
    traceback resets per raise (no linear chain growth), identity is
    preserved, and a set ``__cause__`` survives."""
    mock = MockLLMProvider()
    err = LLMKitRateLimitError("mock", 429, "slow down")
    err.__cause__ = ValueError("upstream")
    mock.fail_next_n(err, 3)
    lens = []
    for _ in range(3):
        with pytest.raises(LLMKitRateLimitError) as exc_info:
            mock.complete(CompletionRequest("m1", [Message(Role.USER, "hi")]))
        assert exc_info.value is err
        assert isinstance(exc_info.value.__cause__, ValueError)
        tb = exc_info.value.__traceback__
        depth = 0
        while tb is not None:
            depth += 1
            tb = tb.tb_next
        lens.append(depth)
    assert lens[0] == lens[1] == lens[2], lens


@pytest.mark.asyncio
async def test_acomplete_stream_model_shows_up_in_list_models():
    """The async stream twin counts toward the seen set too."""
    mock = MockLLMProvider()
    async for _ in mock.acomplete_stream(CompletionRequest("stream-only", [Message(Role.USER, "hi")])):
        pass
    assert "stream-only" in mock.list_models()


def test_complete_stream_model_shows_up_in_list_models():
    """The sync stream twin counts toward the seen set too."""
    mock = MockLLMProvider()
    for _ in mock.complete_stream(CompletionRequest("sync-stream-only", [Message(Role.USER, "hi")])):
        pass
    assert "sync-stream-only" in mock.list_models()


def test_mock_records_and_applies_the_strip_knob():
    """The mock exercises the include_reasoning contract instead of
    dropping it: the knob records on the CallRecord, the default arm
    rides the strip law's one home, and the routing knobs forward to
    the exercise path (output_cap/model_info ride the bridge
    contract; reasoning stays absent here -- the mock's declared
    capability set honestly refuses it, which is its own law)."""
    mock = MockLLMProvider()

    request = CompletionRequest(
        "mock/helmsman", [Message(Role.USER, "hi")],
        include_reasoning=False, structured_output=True,
        output_cap=100,
    )
    resp = mock.complete(request)

    rec = mock.calls[-1]
    assert rec.include_reasoning is False
    assert rec.structured_output is True
    # The default face's default body carries no reasoning text; the
    # strip call is the contract's pin (the default arm is a full
    # request face now, not a bypass).
    assert resp.reasoning is None
    from llmkit.errors import LLMKitNotSupportedError

    with pytest.raises(LLMKitNotSupportedError, match="does not support reasoning"):
        mock.complete(
            CompletionRequest("mock/helmsman", [Message(Role.USER, "hi")],
                              reasoning="on"))


def test_mock_strips_scripted_reasoning_on_include_false():
    """The scripted arm rides the same strip law: a scripted response
    carrying reasoning text has it removed when the request says
    include_reasoning=False; the same request without the knob
    carries the text -- the two-leg pin proves the strip is the law,
    never a no-op."""
    from llmkit.types import ChatResponse, empty_usage

    mock = MockLLMProvider()
    carrier = ChatResponse(
        text="scripted", raw={}, model="mock/helmsman", provider="mock",
        usage=empty_usage(), finish_reason="stop", reasoning="CARRIER")
    mock.responses["complete"] = carrier
    off = mock.complete(CompletionRequest(
        "mock/helmsman", [Message(Role.USER, "hi")],
        include_reasoning=False))
    assert off.reasoning is None
    unset = mock.complete(CompletionRequest(
        "mock/helmsman", [Message(Role.USER, "hi")]))
    assert unset.reasoning == "CARRIER"


def test_mock_transport_echoes_the_forwarded_knobs():
    """The payload builder echoes the three forwarded knobs (reasoning,
    output_cap, model_info): a payload-echo assertion runs for the
    right reason -- a dropped knob cannot masquerade as absence."""
    from llmkit.providers.mock.data import _MOCK_MODELS
    from llmkit.providers.mock.transport import _mock_build_payload

    payload = _mock_build_payload(
        "m", [], reasoning="on", output_cap=100, model_info=None)
    assert payload["reasoning"] == "on"
    assert payload["output_cap"] == 100
    assert "model_info" not in payload
    payload2 = _mock_build_payload(
        "m", [], model_info=_MOCK_MODELS[0])
    assert payload2["model_info"]["id"] == _MOCK_MODELS[0].id


def test_mock_transport_return_seam_strips(monkeypatch):
    """The transport-return seam is the strip's third arm: a
    reasoning-bearing response arriving from the exercise path is
    stripped on include_reasoning=False and carried on unset (the
    non-vacuous pin the default face cannot make)."""
    from llmkit.types import ChatResponse, empty_usage

    carrier = ChatResponse(
        text="seam", raw={}, model="mock/helmsman", provider="mock",
        usage=empty_usage(), finish_reason="stop", reasoning="SEAM")

    mock = MockLLMProvider()
    monkeypatch.setattr(mock, "_do_complete", lambda *a, **k: carrier)
    off = mock.complete(CompletionRequest(
        "mock/helmsman", [Message(Role.USER, "hi")],
        include_reasoning=False))
    assert off.reasoning is None

    mock2 = MockLLMProvider()
    monkeypatch.setattr(mock2, "_do_complete", lambda *a, **k: carrier)
    unset = mock2.complete(CompletionRequest(
        "mock/helmsman", [Message(Role.USER, "hi")]))
    assert unset.reasoning == "SEAM"
