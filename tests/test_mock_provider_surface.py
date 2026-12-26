"""Tests for ``MockLLMProvider`` (spec 099).

Covers:
- CallRecord records failed calls (bug fix: record.response / record.raised_error)
- fail_next_n multi-shot error simulation
- Callable responses (per-call routing based on message content)
- CallRecord.response on streaming (None — streaming yields chunks, not a ChatResponse)
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import pytest

from llmkit import Message, Role, ChatResponse
from llmkit.errors import LLMKitConfigurationError, LLMKitAuthError, LLMKitProviderError, LLMKitRateLimitError
from llmkit.providers.mock import MockLLMProvider


# ---------------------------------------------------------------------------
# CallRecord records failed calls (bug fix)
# ---------------------------------------------------------------------------


class TestCallRecordResponseOnError:
    def test_call_record_response_set_on_success(self):
        """On a successful complete(), record.response is a ChatResponse
        and record.raised_error is None."""
        mock = MockLLMProvider()
        mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        call = mock.calls[-1]
        assert call.raised_error is None
        assert isinstance(call.response, ChatResponse)
        assert "helmsman" in call.response.text

    def test_call_record_raised_error_set_on_fail_next(self):
        """On fail_next() + complete(), record.raised_error is the error
        and record.response is None."""
        mock = MockLLMProvider()
        err = LLMKitAuthError("mock", 401, "bad key")
        mock.fail_next(err)
        with pytest.raises(LLMKitAuthError):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        call = mock.calls[-1]
        assert call.raised_error is err
        assert call.response is None

    def test_call_record_raised_error_set_on_responses_exception(self):
        """When responses["complete"] is an Exception, record.raised_error
        is that exception and record.response is None."""
        mock = MockLLMProvider()
        err = LLMKitProviderError("mock", 500, "boom")
        mock.responses["complete"] = err
        with pytest.raises(LLMKitProviderError):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        call = mock.calls[-1]
        assert call.raised_error is err
        assert call.response is None

    def test_call_record_visible_on_error(self):
        """A failed call is still appended to self.calls (not silently
        dropped). len(mock.calls) == 1 after one failed call."""
        mock = MockLLMProvider()
        mock.fail_next(LLMKitProviderError("mock", 503, "down"))
        with pytest.raises(LLMKitProviderError):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert len(mock.calls) == 1
        assert mock.calls[0].raised_error is not None
        assert mock.calls[0].response is None

    def test_call_record_multiple_failed_calls(self):
        """fail_next_n(error, n=3) — 3 failed calls, all visible in
        self.calls with raised_error set."""
        mock = MockLLMProvider()
        err = LLMKitRateLimitError("mock", 429, "slow")
        mock.fail_next_n(err, n=3)
        for _ in range(3):
            with pytest.raises(LLMKitRateLimitError):
                mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert len(mock.calls) == 3
        for call in mock.calls:
            assert call.raised_error is err
            assert call.response is None


# ---------------------------------------------------------------------------
# fail_next_n
# ---------------------------------------------------------------------------


class TestFailNextN:
    def test_fail_next_n_fails_n_times(self):
        """fail_next_n(error, n=3): first 3 calls raise, 4th succeeds."""
        mock = MockLLMProvider()
        mock.fail_next_n(LLMKitProviderError("mock", 503, "down"), n=3)
        for _ in range(3):
            with pytest.raises(LLMKitProviderError, match="down"):
                mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        # 4th call succeeds
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert "helmsman" in resp.text

    def test_fail_next_n_one_equals_fail_next(self):
        """fail_next_n(error, n=1) behaves like fail_next(error)."""
        mock = MockLLMProvider()
        mock.fail_next_n(LLMKitAuthError("mock", 401, "nope"), n=1)
        # First call raises
        with pytest.raises(LLMKitAuthError, match="nope"):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        # Second call succeeds
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert "helmsman" in resp.text

    def test_fail_next_n_zero_raises_valueerror(self):
        """fail_next_n(error, n=0) raises ValueError."""
        mock = MockLLMProvider()
        with pytest.raises(LLMKitConfigurationError, match="n must be a non-bool integer >= 1"):
            mock.fail_next_n(LLMKitProviderError("mock", 500, "x"), n=0)
        # bool is an int subclass: True would ride as one failure.
        with pytest.raises(LLMKitConfigurationError, match="non-bool"):
            mock.fail_next_n(LLMKitProviderError("mock", 500, "x"), n=True)

    def test_fail_next_n_works_across_methods(self):
        """fail_next_n(error, n=2): first call to complete() raises,
        second call to embed() raises, third call to complete() succeeds."""
        mock = MockLLMProvider()
        mock.fail_next_n(LLMKitProviderError("mock", 503, "cross-method"), n=2)
        # 1st: complete raises
        with pytest.raises(LLMKitProviderError, match="cross-method"):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        # 2nd: embed raises
        with pytest.raises(LLMKitProviderError, match="cross-method"):
            mock.embed("compass", ["hello"])
        # 3rd: complete succeeds
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert "helmsman" in resp.text

    def test_fail_next_n_different_n_values(self):
        """Test with n=2 and n=5 to verify counting logic."""
        # n=2
        mock = MockLLMProvider()
        mock.fail_next_n(LLMKitAuthError("mock", 401, "two"), n=2)
        with pytest.raises(LLMKitAuthError):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "a")]))
        with pytest.raises(LLMKitAuthError):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "b")]))
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "c")]))
        assert "helmsman" in resp.text

        # n=5
        mock2 = MockLLMProvider()
        mock2.fail_next_n(LLMKitProviderError("mock", 500, "five"), n=5)
        for i in range(5):
            with pytest.raises(LLMKitProviderError):
                mock2.complete(CompletionRequest("helmsman", [Message(Role.USER, f"msg-{i}")]))
        resp2 = mock2.complete(CompletionRequest("helmsman", [Message(Role.USER, "after")]))
        assert "helmsman" in resp2.text


# ---------------------------------------------------------------------------
# Callable responses
# ---------------------------------------------------------------------------


class TestCallableResponses:
    def test_callable_returns_chatresponse(self):
        """Callable returning a ChatResponse — used directly."""
        mock = MockLLMProvider(
            responses={"complete": lambda **kw: ChatResponse(text="custom")}
        )
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert resp.text == "custom"
        assert isinstance(resp, ChatResponse)

    def test_callable_returns_string(self):
        """Callable returning a str — auto-wrapped in ChatResponse."""
        mock = MockLLMProvider(
            responses={"complete": lambda **kw: "hello world"}
        )
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert resp.text == "hello world"
        assert isinstance(resp, ChatResponse)
        assert resp.model == "helmsman"
        assert resp.provider == "mock"

    def test_callable_returns_dict(self):
        """Callable returning a dict — treated as dict shorthand."""
        mock = MockLLMProvider(
            responses={
                "complete": lambda **kw: {
                    "text": "from dict",
                    "model": "test",
                    "finish_reason": "stop",
                }
            }
        )
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert resp.text == "from dict"

    def test_callable_returns_exception(self):
        """Callable returning a BaseException — the method raises it."""
        mock = MockLLMProvider(
            responses={
                "complete": lambda **kw: LLMKitAuthError("mock", 401, "from callable")
            }
        )
        with pytest.raises(LLMKitAuthError, match="from callable"):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))

    def test_callable_returns_none(self):
        """Callable returning None — falls through to default deterministic."""
        mock = MockLLMProvider(
            responses={"complete": lambda **kw: None}
        )
        resp = mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hello")]))
        # Default deterministic response includes model name
        assert "helmsman" in resp.text
        assert "hello" in resp.text

    def test_callable_raises_exception(self):
        """Callable that raises directly — exception propagates and
        record.raised_error is set."""
        def boom(**kw):
            raise LLMKitAuthError("mock", 403, "raised directly")

        mock = MockLLMProvider(responses={"complete": boom})
        with pytest.raises(LLMKitAuthError, match="raised directly"):
            mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        call = mock.calls[-1]
        assert isinstance(call.raised_error, LLMKitAuthError)
        assert call.raised_error.message == "raised directly"
        assert call.response is None

    def test_callable_inspects_messages(self):
        """Callable reads messages[0].content to route by system prompt."""
        def router(**kw):
            messages = kw.get("messages", [])
            if not messages:
                return ChatResponse(text="no messages")
            system_content = messages[0].content
            if isinstance(system_content, str) and "code specialist" in system_content.lower():
                return ChatResponse(text='{"findings": [], "summary": "ok"}')
            return ChatResponse(text="default route")

        mock = MockLLMProvider(responses={"complete": router})
        resp1 = mock.complete(CompletionRequest("helmsman", [
            Message(Role.SYSTEM, "You are a code specialist."),
            Message(Role.USER, "review this"),
        ]))
        assert resp1.text == '{"findings": [], "summary": "ok"}'

        resp2 = mock.complete(CompletionRequest("helmsman", [
            Message(Role.SYSTEM, "You are a helpful assistant."),
            Message(Role.USER, "hi"),
        ]))
        assert resp2.text == "default route"

    def test_callable_receives_model_and_messages(self):
        """Callable receives model= and messages= as keyword arguments."""
        captured = {}

        def spy(**kw):
            captured.update(kw)
            return ChatResponse(text="ok")

        mock = MockLLMProvider(responses={"complete": spy})
        mock.complete(CompletionRequest("helmsman", [Message(Role.USER, "test")]))
        assert captured.get("model") == "helmsman"
        assert captured.get("messages") is not None
        assert len(captured["messages"]) == 1
        assert captured["messages"][0].role == Role.USER

    @pytest.mark.asyncio
    async def test_callable_works_with_async(self):
        """Callable response works with acomplete()."""
        mock = MockLLMProvider(
            responses={"complete": lambda **kw: ChatResponse(text="async callable")}
        )
        resp = await mock.acomplete(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert resp.text == "async callable"
        assert isinstance(resp, ChatResponse)

    def test_callable_does_not_affect_streaming(self):
        """Callable responses["complete_stream"] is not supported —
        streaming uses iterables. Verify streaming still works with
        non-callable responses."""
        # Set a callable for "complete" only; streaming should still
        # use the default deterministic chunks.
        mock = MockLLMProvider(
            responses={"complete": lambda **kw: ChatResponse(text="from callable")}
        )
        chunks = list(mock.complete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")])))
        assert len(chunks) == 3
        assert chunks[0].text == "Mock "
        assert chunks[1].text == "response "
        assert "helmsman" in chunks[2].text
        assert chunks[2].finish_reason == "stop"


# ---------------------------------------------------------------------------
# CallRecord response field on streaming
# ---------------------------------------------------------------------------


class TestStreamCallRecord:
    def test_stream_call_record_response_is_none(self):
        """After complete_stream(), record.response is None (streaming
        doesn't return a single ChatResponse)."""
        mock = MockLLMProvider()
        list(mock.complete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")])))
        call = mock.calls[-1]
        assert call.method == "complete_stream"
        assert call.response is None
        assert call.raised_error is None
# ---------------------------------------------------------------------------
# regression pins
# ---------------------------------------------------------------------------


class TestMC_UnknownKwargs:
    """Reject unknown config kwargs, matching real providers'
    fail-closed contract. (The old mock silently ignored them via
    **_unused, so a typo'd base_url/api_key in provider_configs would
    never surface.)"""

    def test_rejects_unknown_kwarg(self):
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            MockLLMProvider(api_key="x")

    def test_rejects_multiple_unknown_kwargs(self):
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            MockLLMProvider(base_url="http://x", timeout=5)

    def test_accepts_known_kwargs(self):
        m = MockLLMProvider(responses={}, embed_dim=4)
        assert m.embed_dim == 4

    def test_registry_build_with_config_kwargs_now_fails(self):
        """build_provider('mock', api_key='x') must fail loud."""
        from llmkit.providers import build_provider
        with pytest.raises(TypeError):
            build_provider("mock", api_key="x")


class TestMC_FinalChunk:
    """The default terminal chunk carries final=True so a consumer
    inspecting chunk.final can detect the stream end."""

    def test_sync_terminal_final_true(self):
        mock = MockLLMProvider()
        chunks = list(mock.complete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")])))
        assert chunks[-1].final is True
        assert chunks[0].final in (False, None)
        assert chunks[1].final in (False, None)

    @pytest.mark.asyncio
    async def test_async_terminal_final_true(self):
        mock = MockLLMProvider()
        chunks = [c async for c in mock.acomplete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))]
        assert chunks[-1].final is True

    def test_canned_stream_unaffected(self):
        from llmkit.types import StreamChunk
        canned = [StreamChunk(text="x", raw={}, final=True)]
        mock = MockLLMProvider(responses={"complete_stream": canned})
        chunks = list(mock.complete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")])))
        assert chunks[0].final is True


class TestMC_EmptyEmbedRecorded:
    """embed(model, []) now records a CallRecord (previously the
    early return skipped _record_call entirely)."""

    def test_empty_embed_records_call(self):
        mock = MockLLMProvider()
        out = mock.embed("helmsman", [])
        assert out == []
        assert any(c.method == "embed" for c in mock.calls)

    def test_empty_embed_pending_error_still_fires(self):
        mock = MockLLMProvider()
        mock.fail_next(LLMKitProviderError("mock", 503, "down"))
        with pytest.raises(LLMKitProviderError):
            mock.embed("helmsman", [])

    @pytest.mark.asyncio
    async def test_empty_aembed_records_call(self):
        mock = MockLLMProvider()
        out = await mock.aembed("helmsman", [])
        assert out == []
        assert any(c.method == "aembed" for c in mock.calls)


class TestMC_StreamExit:
    """The generator body runs under the recording context, so a
    canned-iterable exception reaches record.raised_error; early
    abandonment (GeneratorExit) is not treated as an error."""

    def test_canned_iterable_error_recorded(self):
        def bad():
            raise LLMKitProviderError("mock", 500, "canned boom")
            yield  # pragma: no cover (turns this into a generator)

        mock = MockLLMProvider(responses={"complete_stream": bad()})
        with pytest.raises(LLMKitProviderError, match="canned boom"):
            list(mock.complete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")])))
        assert mock.calls[-1].raised_error is not None
        assert "canned boom" in str(mock.calls[-1].raised_error)

    def test_early_abandonment_not_an_error(self):
        """Consuming part of a stream and abandoning it is normal
        caller behavior -- it must not surface as raised_error."""
        mock = MockLLMProvider()
        gen = mock.complete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")]))
        assert next(gen).text == "Mock "
        gen.close()  # raises GeneratorExit inside the generator
        # No exception from the consumer's side; the record's
        # raised_error stays None because GeneratorExit is re-raised
        # without being recorded.
        assert mock.calls[-1].raised_error is None

    def test_default_stream_no_error(self):
        mock = MockLLMProvider()
        list(mock.complete_stream(CompletionRequest("helmsman", [Message(Role.USER, "hi")])))
        assert mock.calls[-1].raised_error is None
