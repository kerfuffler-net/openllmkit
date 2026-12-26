"""The OpenAI Responses provider: the wire adapter for
``/v1/responses`` (spec 116).

Provider = wire adapter is the house precedent (the vllm provider
exists for exactly this pattern): one credential family, one catalog
home, one transport family -- a different wire. Everything shared
rides ``OpenAIProvider`` by inheritance (transport, retries, caps,
hooks, the cleartext guard, the model listing); this module owns only
the URL, the payload builder, the parser, and the provider identity.
The chat wire of providers.openai stays byte-untouched."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

from llmkit.provider import _apply_include_reasoning
from llmkit.providers.openai_responses.convert_responses import _build_responses_payload
from llmkit.providers.openai_responses.parse_responses import (
    ResponsesResult,
    _responses_response_to_chat,
)
from llmkit.providers.openai_responses.sse_responses import (
    _new_responses_stream_state,
    _responses_stream_final,
    _responses_stream_step,
)
from llmkit.stream_pump import aiter_sse_lines, iter_sse_lines
from llmkit.stream_template import (
    StreamHooks,
    _preflight,
    astream_template,
    build_stream_timeout,
    stream_http_error,
    stream_template,
)

# The sync bridge rides _do_complete and its async twin (the shared
# orchestration templates); the stream twins drive the wire's
# semantic-event pump through the shared skeleton, and the chat SSE
# policy is never driven under this provider key.
from llmkit.providers.openai.provider import OpenAIProvider

if TYPE_CHECKING:
    from typing import AsyncGenerator, Generator

    from llmkit.request import CompletionRequest
    from llmkit.types import StreamChunk


class OpenAIResponsesProvider(OpenAIProvider):
    """``/v1/responses`` on the OpenAI credential family.

    Config: identical to the chat-wire provider (``api_key`` /
    ``OPENAI_API_KEY``, ``base_url`` / ``OPENAI_BASE_URL``, the
    timeout faces) -- one credential serves both wires; the wire is
    the provider key, not a config face."""

    provider_key = "openai-responses"
    # reasoning_text=True: the wire carries reasoning items natively
    # (summary extraction rides the parser; the strip law rides the
    # shared _apply_include_reasoning one home). Model listing reuses
    # the inherited /v1/models walk (one credential family). The
    # declaration rebuilds the parent's object by flag -- new parent
    # capabilities ride here automatically; a fresh
    # ProviderCapabilities(...) would silently revert them.
    capabilities = replace(OpenAIProvider.capabilities,
                           reasoning_text=True)
    # (The inherited degrade seam serves as-is: this wire declares
    # reasoning_text=True, so the seam's declaration read turns
    # every request into None -- the note is the degradation of an
    # un-honored ask, and nothing degrades on a wire that carries
    # the text.)

    def complete(self, request: "CompletionRequest") -> ResponsesResult:
        """Run a Responses-wire completion for ``request``.

        The payload rides the Responses envelope (``/v1/responses``);
        the result lands as ``ResponsesResult`` (a ``ChatResponse``
        subclass). ``_apply_include_reasoning`` strips
        ``ChatResponse.reasoning`` on an explicit False.
        """
        model = request.model
        messages = request.messages
        resp = self._do_complete(
            model, messages,
            url=f"{self.base_url}/v1/responses",
            headers=self._headers(),
            build_payload=_build_responses_payload,
            parse_response=_responses_response_to_chat,
            options=request.options,
            format_schema=request.format_schema,
            tools=request.tools,
            tool_choice=request.tool_choice,
            seed=request.seed,
            stop=request.stop,
            reasoning=request.reasoning,
            output_cap=request.output_cap,
            model_info=request.model_info,
        )
        return cast(
            ResponsesResult,
            _apply_include_reasoning(resp, request.include_reasoning))

    async def acomplete(self, request: "CompletionRequest") -> ResponsesResult:
        """Async version of :meth:`complete`."""
        model = request.model
        messages = request.messages
        resp = await self._do_acomplete(
            model, messages,
            url=f"{self.base_url}/v1/responses",
            headers=self._headers(),
            build_payload=_build_responses_payload,
            parse_response=_responses_response_to_chat,
            options=request.options,
            format_schema=request.format_schema,
            tools=request.tools,
            tool_choice=request.tool_choice,
            seed=request.seed,
            stop=request.stop,
            reasoning=request.reasoning,
            output_cap=request.output_cap,
            model_info=request.model_info,
        )
        return cast(
            ResponsesResult,
            _apply_include_reasoning(resp, request.include_reasoning))

    def complete_stream(
            self, request: "CompletionRequest",
    ) -> "Generator[StreamChunk, None, None]":
        """Stream the Responses wire's semantic events (spec 116).

        The chunk contract rides the shared StreamChunk law:
        incremental text deltas, tool calls only when complete (the
        terminal event's response object, flushed cut-off-tolerant on
        truncation), the terminal face (finish_reason + usage) on the
        last chunk. The terminal event resolves through the chat
        parser -- one home for the status/usage/tool-call laws. The
        reasoning summary deltas ride ``chunk.reasoning`` under the
        strip law (``include_reasoning=False`` strips; ``None``
        never strips, twin-consistent with the sync path).
        """
        # Validate BEFORE the payload build: bad input raises the
        # typed request error before the builder can crash in
        # conversion (the ordering law every openai-wire path holds;
        # the skeleton's entry check stays the boundary).
        _preflight("complete_stream", request.messages)
        state = _new_responses_stream_state(self.provider_key)
        payload = _build_responses_payload(
            request.model, request.messages, stream=True,
            options=request.options, format_schema=request.format_schema,
            tools=request.tools, tool_choice=request.tool_choice,
            seed=request.seed, stop=request.stop,
            reasoning=request.reasoning, output_cap=request.output_cap,
            model_info=request.model_info)
        url = f"{self.base_url}/v1/responses"
        yield from stream_template(
            provider_key=self.provider_key,
            method="complete_stream",
            messages=request.messages,
            hooks=StreamHooks(
                open_stream=lambda: self._transport.client().stream(
                    "POST", url, json=payload, headers=self._headers(),
                    timeout=build_stream_timeout(
                        self.stream_connect_timeout, self.stream_timeout),
                ),
                http_error=stream_http_error(
                    self, request.model, request.options),
                events=lambda resp: iter_sse_lines(
                    resp, provider_key=self.provider_key),
                step_fn=lambda sse: _responses_stream_step(
                    sse,
                    state=state,
                    provider_key=self.provider_key,
                    include_reasoning=request.include_reasoning),
                stop_after=lambda: state["lifecycle"].clean_exit,
                lifecycle=state["lifecycle"],
                final_chunk_fn=lambda: _responses_stream_final(state),
            ),
        )

    async def acomplete_stream(
            self, request: "CompletionRequest",
    ) -> "AsyncGenerator[StreamChunk, None]":
        """Async twin of :meth:`complete_stream`."""
        # Validate BEFORE the payload build (twin-consistent with
        # the sync path).
        _preflight("acomplete_stream", request.messages)
        state = _new_responses_stream_state(self.provider_key)
        payload = _build_responses_payload(
            request.model, request.messages, stream=True,
            options=request.options, format_schema=request.format_schema,
            tools=request.tools, tool_choice=request.tool_choice,
            seed=request.seed, stop=request.stop,
            reasoning=request.reasoning, output_cap=request.output_cap,
            model_info=request.model_info)
        url = f"{self.base_url}/v1/responses"
        async for chunk in astream_template(
            provider_key=self.provider_key,
            method="acomplete_stream",
            messages=request.messages,
            hooks=StreamHooks(
                open_stream=lambda: self._transport.async_client().stream(
                    "POST", url, json=payload, headers=self._headers(),
                    timeout=build_stream_timeout(
                        self.stream_connect_timeout, self.stream_timeout),
                ),
                http_error=stream_http_error(
                    self, request.model, request.options),
                events=lambda resp: aiter_sse_lines(
                    resp, provider_key=self.provider_key),
                step_fn=lambda sse: _responses_stream_step(
                    sse,
                    state=state,
                    provider_key=self.provider_key,
                    include_reasoning=request.include_reasoning),
                stop_after=lambda: state["lifecycle"].clean_exit,
                lifecycle=state["lifecycle"],
                final_chunk_fn=lambda: _responses_stream_final(state),
            ),
        ):
            yield chunk
