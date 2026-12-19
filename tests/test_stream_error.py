"""Tests for spec 096: streaming partial text tracking."""

from __future__ import annotations

import pytest

from llmkit.client import LLMClient
from llmkit.errors import LLMKitProviderError, LLMKitStreamError
from llmkit.messages import Message, Role
from llmkit.types import StreamChunk
pytestmark = pytest.mark.usefixtures("_mock_env")



class _ErrorStreamMock:
    """Mock provider that yields some chunks then raises."""

    provider_key = "ollama"

    def __init__(self, chunks, error_cls=RuntimeError, error_msg="stream broke"):
        self._chunks = chunks
        self._error_cls = error_cls
        self._error_msg = error_msg

    def complete_stream(self, request):
        for ch in self._chunks:
            yield ch
        raise self._error_cls(self._error_msg)

    def close(self):
        pass


class _CleanStreamMock:
    """Mock provider that yields chunks and finishes normally."""

    provider_key = "ollama"

    def __init__(self, chunks):
        self._chunks = chunks

    def complete_stream(self, request):
        for ch in self._chunks:
            yield ch

    def close(self):
        pass


def _chunk(text, **kw):
    return StreamChunk(text=text, raw={}, **kw)


class TestStreamErrorClass:
    def test_is_subclass_of_provider_error(self):
        """LLMKitStreamError must be a LLMKitProviderError subclass for compat."""
        assert issubclass(LLMKitStreamError, LLMKitProviderError)

    def test_has_partial_text(self):
        err = LLMKitStreamError("ollama", 503, "server error", partial_text="hello")
        assert err.partial_text == "hello"
        assert err.provider == "ollama"
        assert err.status == 503

    def test_default_partial_text_empty(self):
        err = LLMKitStreamError("ollama", None, "transport error")
        assert err.partial_text == ""

    def test_message_format(self):
        err = LLMKitStreamError("ollama", None, "stream broke", partial_text="hello")
        assert "stream broke" in str(err)
        assert "ollama" in str(err)


class TestPartialTextTracking:
    def test_partial_text_captured_on_error(self):
        """When streaming fails mid-flight, LLMKitStreamError has partial text."""
        mock = _ErrorStreamMock(
            chunks=[_chunk("Hello "), _chunk("world ")],
            error_msg="connection reset",
        )
        client = LLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        chunks = []
        with pytest.raises(LLMKitStreamError) as exc_info:
            for ch in client.complete_stream(
                [Message(Role.USER, "hi")], model="ollama/llama3.2"
            ):
                chunks.append(ch)

        assert exc_info.value.partial_text == "Hello world "
        assert "connection reset" in str(exc_info.value)

    def test_empty_partial_text_on_immediate_error(self):
        """If the stream errors before any chunk, partial_text is empty."""
        mock = _ErrorStreamMock(chunks=[], error_msg="immediate failure")
        client = LLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        with pytest.raises(LLMKitStreamError) as exc_info:
            list(client.complete_stream(
                [Message(Role.USER, "hi")], model="ollama/llama3.2"
            ))

        assert exc_info.value.partial_text == ""

    def test_wrapper_transparent_on_success(self):
        """When streaming succeeds, the wrapper is transparent."""
        mock = _CleanStreamMock(chunks=[
            _chunk("Hello "),
            _chunk("world"),
            _chunk("", finish_reason="stop", usage={"input_tokens": 5, "output_tokens": 2}),
        ])
        client = LLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        texts = []
        for ch in client.complete_stream(
            [Message(Role.USER, "hi")], model="ollama/llama3.2"
        ):
            texts.append(ch.text)

        assert "".join(texts) == "Hello world"

    def test_provider_error_wrapped_in_stream_error(self):
        """LLMKitProviderError from the stream is wrapped in LLMKitStreamError."""
        from llmkit.errors import LLMKitProviderError

        class _ProviderErrorStream:
            provider_key = "ollama"

            def __init__(self):
                self._chunks = [_chunk("partial ")]

            def complete_stream(self, request):
                for ch in self._chunks:
                    yield ch
                raise LLMKitProviderError("ollama", 503, "server error")

            def close(self):
                pass

        client = LLMClient(default_provider="ollama")
        client.swap_provider("ollama", _ProviderErrorStream())

        with pytest.raises(LLMKitStreamError) as exc_info:
            list(client.complete_stream(
                [Message(Role.USER, "hi")], model="ollama/llama3.2"
            ))

        assert exc_info.value.partial_text == "partial "
        assert "server error" in str(exc_info.value)

    def test_not_supported_error_passes_through(self):
        """LLMKitNotSupportedError passes through unwrapped.

        Actionable errors (LLMKitAuthError, LLMKitRateLimitError, LLMKitNotSupportedError)
        pass through stream wrappers unwrapped so callers can catch them
        specifically.
        """
        from llmkit.errors import LLMKitNotSupportedError

        class _NotSupportedMock:
            provider_key = "ollama"

            def complete_stream(self, request):
                yield _chunk("partial ")
                raise LLMKitNotSupportedError(
                    "ollama", "streaming", "try another provider"
                )

            def close(self):
                pass

        client = LLMClient(default_provider="ollama")
        client.swap_provider("ollama", _NotSupportedMock())

        with pytest.raises(LLMKitNotSupportedError) as exc_info:
            list(client.complete_stream(
                [Message(Role.USER, "hi")], model="ollama/llama3.2"
            ))

        # LLMKitNotSupportedError passes through with the original message.
        assert "streaming" in str(exc_info.value)

    def test_chunks_still_yielded_before_error(self):
        """The wrapper yields chunks normally until the error."""
        mock = _ErrorStreamMock(
            chunks=[_chunk("first "), _chunk("second "), _chunk("third")],
            error_msg="died",
        )
        client = LLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        texts = []
        with pytest.raises(LLMKitStreamError):
            for ch in client.complete_stream(
                [Message(Role.USER, "hi")], model="ollama/llama3.2"
            ):
                texts.append(ch.text)

        assert texts == ["first ", "second ", "third"]

    def test_usage_not_recorded_on_mid_stream_failure(self):
        """Usage from a mid-stream failure is NOT recorded.

        The finally block only records on a clean stream exit
        (clean_exit True); a mid-stream failure (clean_exit False)
        leaves client.usage unchanged.
        """
        mock = _ErrorStreamMock(
            chunks=[
                _chunk("hello", usage={"input_tokens": 3, "output_tokens": 1}),
            ],
            error_msg="died after usage",
        )
        client = LLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        with pytest.raises(LLMKitStreamError):
            list(client.complete_stream(
                [Message(Role.USER, "hi")], model="ollama/llama3.2"
            ))

        # Mid-stream failure -> usage NOT recorded.
        assert client.usage.input_tokens == 0
        assert client.usage.output_tokens == 0

    def test_usage_recorded_on_clean_stream_exit(self):
        """Usage from a clean stream exit IS recorded.

        The guard only suppresses recording on mid-stream failure; a
        stream that completes normally still records its final chunk's
        usage.
        """
        mock = _CleanStreamMock(
            chunks=[
                _chunk("hello", usage={"input_tokens": 7, "output_tokens": 11}),
            ],
        )
        client = LLMClient(default_provider="ollama")
        client.swap_provider("ollama", mock)

        list(client.complete_stream(
            [Message(Role.USER, "hi")], model="ollama/llama3.2"
        ))

        assert client.usage.input_tokens == 7
        assert client.usage.output_tokens == 11