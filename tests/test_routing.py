"""Test model-string parsing (the routing rules in spec section 5)."""

from __future__ import annotations

import pytest

from llmkit.client.base import split_model
from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError
pytestmark = pytest.mark.usefixtures("_mock_env")



class TestSplitModel:
    def test_basic(self):
        assert split_model("ollama/llava") == ("ollama", "llava")

    def test_anthropic(self):
        assert split_model("anthropic/claude-opus-4-20250514") == (
            "anthropic",
            "claude-opus-4-20250514",
        )

    def test_model_with_slash_in_name_keeps_first_slash_only(self):
        # Provider prefix is always the first segment. The rest is opaque.
        assert split_model("ollama/some-org/some-model") == (
            "ollama",
            "some-org/some-model",
        )

    def test_no_slash_raises(self):
        with pytest.raises(LLMKitRequestError, match="has no provider prefix"):
            split_model("claude-opus-4-20250514")

    def test_empty_provider_raises(self):
        with pytest.raises(LLMKitRequestError, match="malformed"):
            split_model("/claude-opus-4-20250514")

    def test_empty_model_raises(self):
        with pytest.raises(LLMKitRequestError, match="malformed"):
            split_model("ollama/")


class TestLLMClientRouting:
    """End-to-end: LLMClient resolves model strings to the right provider."""

    def test_bare_model_not_rescued_by_default_provider(self, monkeypatch):
        """A prefixless model string is rejected even when
        default_provider IS set. The default provider satisfies the
        fail-closed validate() and steers `models`/no-model calls; it
        never prefixes a bare model string (spec 070: "Never rescues
        prefixless model strings -- those raise ValueError")."""
        from llmkit import LLMClient
        from llmkit.messages import Message, Role

        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        client = LLMClient(default_provider="mock", default_model="mock/helmsman")
        with pytest.raises(LLMKitRequestError, match="has no provider prefix"):
            client.complete([Message(Role.USER, "hi")], model="helmsman")

    def test_unknown_provider_raises(self):
        from llmkit import LLMClient

        client = LLMClient()
        with pytest.raises(LLMKitConfigurationError, match="Unknown provider"):
            client.list_models(provider="bogus")

    def test_default_model_mock_when_no_env(self, monkeypatch):
        # Fail-closed: no LLMKIT_MODEL env var AND no explicit
        # default_model = LLMKitConfigurationError at construction.
        # (The session _mock_env fixture sets LLMKIT_MODEL, so del it.)
        from llmkit import LLMClient, Message, Role
        from llmkit.errors import LLMKitConfigurationError

        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        # no defaults is legal; the call that names no model fails loud
        from llmkit import Message as _M, Role as _R
        with pytest.raises(LLMKitConfigurationError):
            LLMClient().complete([_M(_R.USER, 'hi')])
        # With an explicit default, construction succeeds.
        client = LLMClient(default_provider="mock", default_model="mock/helmsman")
        resp = client.complete([Message(Role.USER, "hi")])
        assert "helmsman" in resp.text

    def test_default_model_used_when_no_model_arg(self, monkeypatch, client_with_mock, canned_text):
        from llmkit import Message, Role
        from llmkit.types import ChatResponse

        client_with_mock._default_model = "ollama/llava"
        client_with_mock.get_provider("ollama").responses["complete"] = ChatResponse(
            text=canned_text, model="llava"
        )
        resp = client_with_mock.complete([Message(Role.USER, "hi")])
        assert resp.text == canned_text
        # The mock recorded the call.
        call = client_with_mock.get_provider("ollama").calls[-1]
        assert call.method == "complete"
        assert call.model == "llava"

    def test_explicit_model_wins_over_default(self, client_with_mock, canned_text):
        from llmkit import Message, Role
        from llmkit.types import ChatResponse

        client_with_mock._default_model = "ollama/llava"
        client_with_mock.get_provider("ollama").responses["complete"] = ChatResponse(
            text="default", model="llava"
        )
        client_with_mock.get_provider("anthropic").responses["complete"] = ChatResponse(
            text="anthropic path", model="claude-opus-4-20250514"
        )
        resp = client_with_mock.complete(
            [Message(Role.USER, "hi")], model="anthropic/claude-opus-4-20250514"
        )
        assert resp.text == "anthropic path"

    def test_embed_routes_to_default_embed_model(self, client_with_mock):
        client_with_mock._default_embed_model = "ollama/nomic-embed-text"
        client_with_mock.get_provider("ollama").responses["embed"] = [[0.1, 0.2]]
        out = client_with_mock.embed(["hello"])
        assert out == [[0.1, 0.2]]
        call = client_with_mock.get_provider("ollama").calls[-1]
        assert call.method == "embed"
        assert call.model == "nomic-embed-text"
        assert call.texts == ["hello"]


class TestEnvVarNames:
    """Pin the LLMKIT_* env-var names.

    The LLMKIT_* names are the contract: the old
    LLM_MODEL / LLM_PROVIDER / EMBED_MODEL names are no
    longer honored (hard rename, no fallback). If a future
    refactor re-introduces the old names, these tests fail.

    The env-reading entry point is ``ClientConfig.from_env()``:
    these tests construct it and pass it to ``LLMClient``; the
    contract is that ``ClientConfig.default_provider`` (etc.)
    carries the env-resolved value.
    """

    def test_default_provider_reads_llmkit_provider(self, monkeypatch):
        from llmkit import ClientConfig, LLMClient
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.setenv("LLMKIT_PROVIDER", "anthropic")
        cfg = ClientConfig.from_env()
        client = LLMClient(cfg)
        assert client._default_provider == "anthropic"
        assert cfg.default_provider == "anthropic"

    def test_default_model_reads_llmkit_model(self, monkeypatch):
        from llmkit import ClientConfig, LLMClient
        monkeypatch.delenv("LLM_MODEL", raising=False)
        monkeypatch.delenv("EMBED_MODEL", raising=False)
        monkeypatch.setenv("LLMKIT_MODEL", "ollama/llava")
        cfg = ClientConfig.from_env()
        client = LLMClient(cfg)
        assert client._default_model == "ollama/llava"
        assert cfg.default_model == "ollama/llava"

    def test_default_embed_model_reads_llmkit_embed_model(self, monkeypatch):
        from llmkit import ClientConfig, LLMClient
        monkeypatch.delenv("LLM_MODEL", raising=False)
        monkeypatch.delenv("EMBED_MODEL", raising=False)
        monkeypatch.setenv("LLMKIT_EMBED_MODEL", "ollama/nomic-embed-text")
        cfg = ClientConfig.from_env()
        client = LLMClient(cfg)
        assert client._default_embed_model == "ollama/nomic-embed-text"
        assert cfg.default_embed_model == "ollama/nomic-embed-text"

    def test_old_names_not_honored(self, monkeypatch):
        """The old LLM_MODEL / LLM_PROVIDER / EMBED_MODEL are no longer read.

        With no LLMKIT_* env var and no explicit kwarg,
        construction raises LLMKitConfigurationError (fail-closed).
        The old env vars (LLM_PROVIDER etc.) are still not read.
        """
        from llmkit import LLMClient
        from llmkit.errors import LLMKitConfigurationError
        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("LLM_MODEL", "ollama/llava")
        monkeypatch.setenv("EMBED_MODEL", "ollama/nomic-embed-text")
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        # no defaults is legal; the call that names no model fails loud
        from llmkit import Message as _M, Role as _R
        with pytest.raises(LLMKitConfigurationError):
            LLMClient().complete([_M(_R.USER, 'hi')])
        # With an explicit default, the old env vars are ignored.
        client = LLMClient(default_provider="mock", default_model="mock/helmsman")
        assert client._default_provider == "mock"

    def test_default_model_used_when_no_env(self, monkeypatch):
        # Fail-closed: no LLMKIT_MODEL env var + no kwarg =
        # LLMKitConfigurationError. With an explicit default, the
        # mock/helmsman model is used.
        from llmkit import LLMClient, Message, Role
        from llmkit.errors import LLMKitConfigurationError
        monkeypatch.delenv("LLM_MODEL", raising=False)
        monkeypatch.delenv("EMBED_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_EMBED_MODEL", raising=False)
        monkeypatch.delenv("LLMKIT_PROVIDER", raising=False)
        # no defaults is legal; the call that names no model fails loud
        from llmkit import Message as _M, Role as _R
        with pytest.raises(LLMKitConfigurationError):
            LLMClient().complete([_M(_R.USER, 'hi')])
        client = LLMClient(default_provider="mock", default_model="mock/helmsman")
        resp = client.complete([Message(Role.USER, "hi")])
        assert "helmsman" in resp.text


class TestLLMClientCompleteStream:
    """``LLMClient.complete_stream`` routes like ``complete()`` and
    yields ``StreamChunk`` objects from the provider.
    """

    def test_routes_to_correct_provider(self, client_with_mock):
        from llmkit import Message, Role, StreamChunk

        # Wire the mock to yield a few chunks when streamed.
        def fake_stream(request):
            yield StreamChunk(text="Hello", raw={}, finish_reason=None, usage=None)
            yield StreamChunk(text=", ", raw={}, finish_reason=None, usage=None)
            yield StreamChunk(text="world", raw={}, finish_reason="stop", usage={"input_tokens": 1, "output_tokens": 2})

        client_with_mock.get_provider("ollama").complete_stream = fake_stream
        stream = client_with_mock.complete_stream(
            [Message(Role.USER, "hi")], model="ollama/llama3.2"
        )
        chunks = list(stream)
        assert [c.text for c in chunks] == ["Hello", ", ", "world"]
        assert chunks[-1].finish_reason == "stop"

    def test_raises_when_no_model(self, monkeypatch, client_with_mock):
        from llmkit import Message, Role
        from llmkit.errors import LLMKitConfigurationError
        monkeypatch.delenv("LLMKIT_MODEL", raising=False)
        client_with_mock._default_model = None
        # _resolve raises LLMKitConfigurationError, not ValueError.
        with pytest.raises(LLMKitConfigurationError, match="No model specified"):
            list(client_with_mock.complete_stream([Message(Role.USER, "hi")]))

    def test_records_usage_from_final_chunk(self, client_with_mock):
        # complete_stream must see the final chunk to record usage:
        # the client wraps the provider's iterator in a generator
        # that captures the last chunk and records its usage on
        # self.usage after the stream ends.
        from llmkit import Message, Role, StreamChunk

        def fake_stream(request):
            yield StreamChunk(text="Hello", raw={}, usage=None)
            yield StreamChunk(
                text=" world",
                raw={},
                finish_reason="stop",
                usage={"input_tokens": 7, "output_tokens": 11},
            )

        client_with_mock.get_provider("ollama").complete_stream = fake_stream
        chunks = list(client_with_mock.complete_stream(
            [Message(Role.USER, "hi")], model="ollama/llama3.2"
        ))
        assert [c.text for c in chunks] == ["Hello", " world"]
        # Usage recorded from the final chunk.
        assert client_with_mock.usage.input_tokens == 7
        assert client_with_mock.usage.output_tokens == 11
        assert "llama3.2" in client_with_mock.usage.by_model

    def test_records_usage_on_truncated_stream(self, client_with_mock):
        # Truncated streams (no natural finish_reason) still
        # carry usage on the truncated chunk. The fix records
        # usage regardless of whether the stream ended naturally
        # or was cut short.
        from llmkit import Message, Role, StreamChunk

        def fake_stream(request):
            yield StreamChunk(text="partial", raw={}, usage=None)
            yield StreamChunk(
                text="",
                raw={},
                truncated=True,
                finish_reason=None,
                usage={"input_tokens": 3, "output_tokens": 5},
            )

        client_with_mock.get_provider("ollama").complete_stream = fake_stream
        list(client_with_mock.complete_stream(
            [Message(Role.USER, "hi")], model="ollama/llama3.2"
        ))
        assert client_with_mock.usage.input_tokens == 3
        assert client_with_mock.usage.output_tokens == 5

    def test_no_usage_recorded_when_no_chunk_has_usage(self, client_with_mock):
        # Streams that never carry usage (older Ollama models,
        # stub providers) should not record zero-usage entries.
        from llmkit import Message, Role, StreamChunk

        def fake_stream(request):
            yield StreamChunk(text="a", raw={}, usage=None)
            yield StreamChunk(text="b", raw={}, finish_reason="stop", usage=None)

        client_with_mock.get_provider("ollama").complete_stream = fake_stream
        list(client_with_mock.complete_stream(
            [Message(Role.USER, "hi")], model="ollama/llama3.2"
        ))
        # No usage recorded: input_tokens/output_tokens stay 0
        # and the per-model breakdown is empty.
        assert client_with_mock.usage.input_tokens == 0
        assert client_with_mock.usage.output_tokens == 0
        assert "llama3.2" not in client_with_mock.usage.by_model

    def test_no_usage_recorded_when_stream_raises_before_first_chunk(
        self, client_with_mock
    ):
        # If the provider's iterator raises before yielding any
        # chunk, no usage is recorded (consistent with complete(),
        # which doesn't record usage when the call raises).
        # Spec 096: the error is now wrapped in LLMKitStreamError.
        from llmkit import Message, Role, StreamChunk
        from llmkit.errors import LLMKitStreamError

        def fake_stream(request):
            yield StreamChunk(text="never seen", raw={}, usage=None)
            raise RuntimeError("transport boom")

        client_with_mock.get_provider("ollama").complete_stream = fake_stream
        with pytest.raises(LLMKitStreamError, match="transport boom"):
            list(client_with_mock.complete_stream(
                [Message(Role.USER, "hi")], model="ollama/llama3.2"
            ))
        # No usage recorded.
        assert client_with_mock.usage.input_tokens == 0
        assert client_with_mock.usage.output_tokens == 0
        assert "llama3.2" not in client_with_mock.usage.by_model

    def test_usage_not_recorded_when_stream_raises_mid_iteration(
        self, client_with_mock
    ):
        # If the stream raises mid-iteration AFTER a chunk with usage,
        # the usage on that last chunk is NOT recorded: the finally
        # block only records on a clean stream exit (clean_exit True);
        # a mid-stream failure (clean_exit False) leaves client.usage
        # unchanged.
        # Spec 096: the error is still wrapped in LLMKitStreamError.
        from llmkit import Message, Role, StreamChunk
        from llmkit.errors import LLMKitStreamError

        def fake_stream(request):
            yield StreamChunk(text="first", raw={}, usage=None)
            yield StreamChunk(
                text="second",
                raw={},
                usage={"input_tokens": 4, "output_tokens": 6},
            )
            raise RuntimeError("transport boom")

        client_with_mock.get_provider("ollama").complete_stream = fake_stream
        with pytest.raises(LLMKitStreamError, match="transport boom"):
            list(client_with_mock.complete_stream(
                [Message(Role.USER, "hi")], model="ollama/llama3.2"
            ))
        # Mid-stream failure -> usage NOT recorded.
        assert client_with_mock.usage.input_tokens == 0
        assert client_with_mock.usage.output_tokens == 0

    def test_records_usage_when_stream_completes(self, client_with_mock):
        # The guard only suppresses recording on mid-stream failure;
        # a stream that completes normally still records its final
        # chunk's usage.
        from llmkit import Message, Role, StreamChunk

        def fake_stream(request):
            yield StreamChunk(text="first", raw={}, usage=None)
            yield StreamChunk(
                text="second",
                raw={},
                usage={"input_tokens": 4, "output_tokens": 6},
            )

        client_with_mock.get_provider("ollama").complete_stream = fake_stream
        list(client_with_mock.complete_stream(
            [Message(Role.USER, "hi")], model="ollama/llama3.2"
        ))
        assert client_with_mock.usage.input_tokens == 4
        assert client_with_mock.usage.output_tokens == 6

    def test_provider_without_stream_raises_not_supported(self):
        # A provider that does NOT override complete_stream should
        # raise LLMKitNotSupportedError (from the base class default).
        # The MockLLMProvider DOES implement complete_stream, so we
        # build a bare provider subclass that doesn't.
        from llmkit import LLMClient, Message, Role
        from llmkit.errors import LLMKitNotSupportedError
        from llmkit.provider import LLMProvider
        from llmkit.types import ChatResponse

        class BareProvider(LLMProvider):
            provider_key = "bare"

            def complete(self, request):
                model = request.model
                return ChatResponse(text="ok", model=model, provider="bare")

        client = LLMClient()
        client.swap_provider("bare", BareProvider())
        # LLMKitNotSupportedError passes through unwrapped from stream
        # methods (actionable errors callers catch specifically).
        with pytest.raises(LLMKitNotSupportedError, match="streaming"):
            list(client.complete_stream(
                [Message(Role.USER, "hi")], model="bare/anything"
            ))


class TestLLMClientCompleteWithTools:
    """``LLMClient.complete(..., tools=[...])`` forwards to the provider."""

    def test_routes_tools_to_provider(self, client_with_mock):
        from llmkit import Message, Role, Tool
        from llmkit.types import ChatResponse

        tools = [Tool(name="get_weather", description="x", parameters={})]
        # Wire the canned response (the mock checks for ChatResponse
        # instance, not a duck type).
        client_with_mock.get_provider("ollama").responses["complete"] = ChatResponse(
            text="ok", model="llama3.2", provider="ollama",
        )
        client_with_mock.complete(
            [Message(Role.USER, "hi")],
            model="ollama/llama3.2", tools=tools,
        )
        last = client_with_mock.get_provider("ollama").calls[-1]
        assert last.method == "complete"
        assert last.tools == tools


    def test_complete_stream_rejects_tools_kwarg(self, client_with_mock):
        """Streaming with tools on a provider that doesn't override
        complete_stream raises LLMKitNotSupportedError.

        Anthropic and OpenAI override complete_stream and emit
        complete StreamChunk.tool_calls. Providers that don't
        override (e.g. MockLLMProvider, future providers) inherit
        the base class's LLMKitNotSupportedError -- callers fall back
        to complete() for tool calls on those providers.
        """
        from llmkit import Message, Role, Tool
        from llmkit.errors import LLMKitNotSupportedError

        tools = [Tool(name="get_weather", description="x", parameters={})]
        # MockLLMProvider has its own complete_stream; the base
        # class's check applies to
        # providers that DON'T override. We test the
        # not-overridden path by building a bare provider
        # subclass and adding it to the client.
        from llmkit.provider import LLMProvider
        from llmkit.types import ChatResponse

        class BareProvider(LLMProvider):
            provider_key = "bare"

            def complete(self, request):
                model = request.model
                return ChatResponse(text="ok", model=model, provider="bare")

        client_with_mock.swap_provider("bare", BareProvider())
        # LLMKitNotSupportedError passes through unwrapped.
        with pytest.raises(LLMKitNotSupportedError, match="streaming with tools"):
            list(client_with_mock.complete_stream(
                [Message(Role.USER, "hi")], model="bare/anything", tools=tools,
            ))

    def test_complete_stream_accepts_tools_for_overriding_providers(
        self, client_with_mock
    ):
        """Providers that override complete_stream support
        tools. MockLLMProvider.complete_stream records the call
        and yields default chunks; the routing layer passes
        tools through to it.
        """
        from llmkit import Message, Role, Tool
        tools = [Tool(name="get_weather", description="x", parameters={})]
        chunks = list(client_with_mock.complete_stream(
            [Message(Role.USER, "hi")], model="ollama/llama3.2", tools=tools,
        ))
        # Default MockLLMProvider.complete_stream yields three
        # chunks ('Mock ' + 'response ' + 'from {model}.').
        assert len(chunks) == 3
        # Mock recorded the call with tools passed through.
        last = client_with_mock.get_provider("ollama").calls[-1]
        assert last.method == "complete_stream"
        assert last.tools == tools

    def test_complete_stream_rejects_options_tools(self, client_with_mock):
        """Streaming with options['tools'] on a not-overriding
        provider also raises LLMKitNotSupportedError.
        """
        from llmkit import Message, Role
        from llmkit.errors import LLMKitNotSupportedError
        from llmkit.provider import LLMProvider
        from llmkit.types import ChatResponse

        class BareProvider(LLMProvider):
            provider_key = "bare"
            def complete(self, request):
                model = request.model
                return ChatResponse(text="ok", model=model, provider="bare")

        client_with_mock.swap_provider("bare", BareProvider())
        # LLMKitNotSupportedError passes through unwrapped.
        with pytest.raises(LLMKitNotSupportedError, match="streaming with tools"):
            list(client_with_mock.complete_stream(
                [Message(Role.USER, "hi")], model="bare/anything",
                options={"tools": [{"name": "x"}]},
            ))


class TestMessageValidation:
    """The Message dataclass validates content shape per role."""

    def test_role_tool_requires_tool_result_blocks(self):
        # Construction stores; the API boundary raises.
        from llmkit import Message, Role, TextBlock
        from llmkit.messages import validate_messages
        m = Message(Role.TOOL, [TextBlock("not a tool result")])
        with pytest.raises(LLMKitRequestError, match="ToolResultBlock"):
            validate_messages([m])

    def test_role_tool_accepts_tool_result_list(self):
        from llmkit import Message, Role, ToolResultBlock
        # Should not raise.
        Message(Role.TOOL, [
            ToolResultBlock(tool_call_id="call_1", content="result"),
        ])

    def test_role_tool_rejects_string_content(self):
        # A bare string for a TOOL role is rejected: the caller must
        # pass an explicit ToolResultBlock (no silent coercion to an
        # empty-tool_call_id ToolResultBlock).
        from llmkit import Message, Role
        from llmkit.messages import validate_messages
        m = Message(Role.TOOL, "loose result string")
        with pytest.raises(LLMKitRequestError, match="ToolResultBlock"):
            validate_messages([m])

    def test_user_accepts_tool_use_blocks(self):
        # An assistant message with tool calls carries ToolUseBlock
        # in the content list. The validator must accept that.
        from llmkit import Message, Role, TextBlock, ToolUseBlock
        msg = Message(Role.ASSISTANT, [
            TextBlock("Checking..."),
            ToolUseBlock(id="call_1", name="get_weather", input={"city": "Paris"}),
        ])
        assert len(msg.content) == 2

    def test_tool_use_block_id_must_be_non_empty(self):
        # An empty ToolUseBlock.id cannot be addressed by any
        # ToolResultBlock.tool_call_id later in the graph.
        from llmkit import Message, Role, ToolUseBlock
        from llmkit.messages import validate_messages
        m = Message(Role.ASSISTANT, [ToolUseBlock(id="", name="f", input={})])
        with pytest.raises(LLMKitRequestError, match="non-empty"):
            validate_messages([m])

    def test_tool_result_block_id_must_be_non_empty(self):
        # An empty ToolResultBlock.tool_call_id resolves nothing: the
        # result must name the ToolUseBlock.id it closes.
        from llmkit import Message, Role, ToolResultBlock
        from llmkit.messages import validate_messages
        m = Message(Role.TOOL, [ToolResultBlock(tool_call_id="", content="r")])
        with pytest.raises(LLMKitRequestError, match="non-empty"):
            validate_messages([m])


class TestPing:
    """LLMClient.ping() health check."""

    def test_ping_default_provider(self, client_with_mock):
        client_with_mock.get_provider("ollama").list_models = lambda: ["llama3.2"]
        result = client_with_mock.ping()
        assert result.ok is True
        assert result.model_count == 1
        assert result.latency_ms >= 0

    def test_ping_explicit_provider(self, client_with_mock):
        client_with_mock.get_provider("ollama").list_models = lambda: ["a", "b", "c"]
        result = client_with_mock.ping(provider="ollama")
        assert result.ok is True
        assert result.model_count == 3

    def test_ping_failure_captures_error(self, client_with_mock):
        def boom():
            raise ConnectionError("network down")
        client_with_mock.get_provider("ollama").list_models = boom
        result = client_with_mock.ping()
        assert result.ok is False
        assert result.error == "ConnectionError"
        assert isinstance(result.error_obj, ConnectionError)

    def test_ping_default_mock_provider(self):
        # Default provider is "mock", so ping() succeeds without
        # explicit provider config. ``LLMClient()`` (no args) is
        # explicit-only and does NOT consult env vars at
        # construction; the env-driven path is
        # ``LLMClient(ClientConfig.from_env())``.
        # The ``_mock_env`` fixture sets ``LLMKIT_PROVIDER=mock``,
        # so ``from_env()`` resolves the default; ping() then
        # succeeds.
        from llmkit import ClientConfig, LLMClient
        client = LLMClient(ClientConfig.from_env())
        result = client.ping()
        assert result.ok is True


class TestUsageTracking:
    """LLMClient.usage accumulates token counts and cost per call."""

    def test_usage_starts_at_zero(self, client_with_mock):
        assert client_with_mock.usage.input_tokens == 0
        assert client_with_mock.usage.output_tokens == 0
        assert client_with_mock.usage.cost_usd is None

    def test_complete_records_usage(self, client_with_mock):
        from llmkit import Message, Role
        from llmkit.types import ChatResponse
        client_with_mock.get_provider("ollama").responses["complete"] = ChatResponse(
            text="ok", model="llama3.2", provider="ollama",
            usage={"input_tokens": 100, "output_tokens": 50},
        )
        client_with_mock.complete([Message(Role.USER, "hi")],
                                  model="ollama/llama3.2")
        assert client_with_mock.usage.input_tokens == 100
        assert client_with_mock.usage.output_tokens == 50

    def test_complete_accumulates_across_calls(self, client_with_mock):
        from llmkit import Message, Role
        from llmkit.types import ChatResponse
        for n in range(3):
            client_with_mock.get_provider("ollama").responses["complete"] = ChatResponse(
                text="ok", model="llama3.2", provider="ollama",
                usage={"input_tokens": 10, "output_tokens": 5},
            )
            client_with_mock.complete([Message(Role.USER, "hi")],
                                      model="ollama/llama3.2")
        assert client_with_mock.usage.input_tokens == 30
        assert client_with_mock.usage.output_tokens == 15

    def test_complete_with_no_usage_is_noop(self, client_with_mock):
        from llmkit import Message, Role
        from llmkit.types import ChatResponse
        client_with_mock.get_provider("ollama").responses["complete"] = ChatResponse(
            text="ok", model="llama3.2", provider="ollama",
        )
        client_with_mock.complete([Message(Role.USER, "hi")],
                                  model="ollama/llama3.2")
        assert client_with_mock.usage.input_tokens == 0

    def test_reset_usage_clears_accumulator(self, client_with_mock):
        from llmkit import Message, Role
        from llmkit.types import ChatResponse
        client_with_mock.get_provider("ollama").responses["complete"] = ChatResponse(
            text="ok", model="llama3.2", provider="ollama",
            usage={"input_tokens": 100, "output_tokens": 50},
        )
        client_with_mock.complete([Message(Role.USER, "hi")],
                                  model="ollama/llama3.2")
        client_with_mock.reset_usage()
        assert client_with_mock.usage.input_tokens == 0
        assert client_with_mock.usage.output_tokens == 0


class TestStreamChunkToolCalls:
    """StreamChunk gains a tool_calls field."""

    def test_default_empty(self):
        from llmkit.types import StreamChunk
        chunk = StreamChunk(text="hello", raw={})
        assert chunk.tool_calls == []

    def test_with_tool_calls(self):
        from llmkit.types import StreamChunk, ToolCall
        chunk = StreamChunk(
            text="",
            raw={},
            finish_reason="tool_use",
            tool_calls=[ToolCall(id="x", name="get_weather", arguments={"city": "Paris"})],
        )
        assert len(chunk.tool_calls) == 1
        assert chunk.tool_calls[0].name == "get_weather"


class TestProviderCacheManagement:
    """``invalidate_provider`` and ``swap_provider`` provide public
    encapsulation for the CLI's ``/model`` rollback path: the CLI
    must not reach into ``client._providers`` directly."""

    def test_invalidate_provider_removes_cached_instance(self):
        from llmkit import LLMClient
        from llmkit.providers.mock import MockLLMProvider
        client = LLMClient()
        client.swap_provider("mock", MockLLMProvider())
        assert "mock" in client._providers
        client.invalidate_provider("mock")
        assert "mock" not in client._providers

    def test_invalidate_provider_noop_when_not_cached(self):
        from llmkit import LLMClient
        client = LLMClient()
        # Should not raise even if the key is missing.
        client.invalidate_provider("never_cached")

    def test_swap_provider_replaces_cached_instance(self):
        from llmkit import LLMClient
        from llmkit.providers.mock import MockLLMProvider
        client = LLMClient()
        original = MockLLMProvider()
        replacement = MockLLMProvider()
        client.swap_provider("mock", original)
        client.swap_provider("mock", replacement)
        assert client.get_provider("mock") is replacement

    def test_swap_provider_inserts_when_not_cached(self):
        from llmkit import LLMClient
        from llmkit.providers.mock import MockLLMProvider
        client = LLMClient()
        replacement = MockLLMProvider()
        client.swap_provider("mock", replacement)
        assert client.get_provider("mock") is replacement

    # -- discarded providers are closed, not leaked ---

    class _SpyProvider:
        """Minimal provider that records close() calls."""
        def __init__(self, key: str):
            self.provider_key = key
            self.closed = 0
        def close(self):
            self.closed += 1

    def test_swap_provider_closes_replaced_instance(self):
        from llmkit import LLMClient
        client = LLMClient()
        original = self._SpyProvider("mock")
        replacement = self._SpyProvider("mock")
        client.swap_provider("mock", original)
        client.swap_provider("mock", replacement)
        assert original.closed == 1
        assert replacement.closed == 0

    def test_swap_provider_insert_no_close_when_not_cached(self):
        from llmkit import LLMClient
        client = LLMClient()
        replacement = self._SpyProvider("mock")
        client.swap_provider("mock", replacement)
        assert replacement.closed == 0

    def test_invalidate_provider_closes_discarded_instance(self):
        from llmkit import LLMClient
        client = LLMClient()
        spy = self._SpyProvider("mock")
        client.swap_provider("mock", spy)
        client.invalidate_provider("mock")
        assert spy.closed == 1

    def test_invalidate_provider_noop_no_close(self):
        from llmkit import LLMClient
        client = LLMClient()
        client.invalidate_provider("never_cached")  # must not raise
