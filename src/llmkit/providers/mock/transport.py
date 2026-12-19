"""Mock provider transport: the canned-response fake HTTP client and transport the template methods run against, plus the mock payload builders and parsers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
import dataclasses
import hashlib
import json

from llmkit.errors import LLMKitRequestError
from llmkit.messages import Message
from llmkit.types import ChatResponse, ReasoningInfo, ToolCall, empty_usage
from llmkit.transport import ProviderTransport
from llmkit.providers.mock.data import _default_complete_body

if TYPE_CHECKING:
    import httpx

    from llmkit.providers.mock.provider import MockLLMProvider


# ---------------------------------------------------------------------------
# Mock HTTP client and callback functions (spec 102)
# ---------------------------------------------------------------------------


def _make_json_response(
    status_code: int = 200,
    body: dict[str, Any] | None = None,
) -> "httpx.Response":
    """Create a real httpx.Response with the given status and JSON body."""
    import httpx

    content = json.dumps(body or {}).encode("utf-8")
    return httpx.Response(
        status_code=status_code,
        content=content,
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "http://mock/complete"),
    )


class _MockProviderTransport(ProviderTransport):
    """Mock wire ops: route post/apost to the mock HTTP client.

    The transport owns the wire ops (the ABC's sync bridge injects
    ``transport.sync_post_coro`` and async callers pass ``transport.apost``),
    so the mock overrides the transport -- not the ABC -- to use
    ``_MockHttpClient`` instead of a real httpx connection.
    """

    def __init__(self, provider: "MockLLMProvider") -> None:
        super().__init__(provider)
        # Typed reference: the superclass field is LLMProvider (which has
        # no _mock_http); the mock transport needs the concrete type.
        self._mock_provider = provider

    def post(self, url: str, **kwargs: Any) -> "httpx.Response":
        """Override to use the mock HTTP client instead of a real one."""
        return self._mock_provider._mock_http.post(url, **kwargs)

    async def apost(self, url: str, **kwargs: Any) -> "httpx.Response":
        """Override to use the mock HTTP client instead of a real one."""
        return await self._mock_provider._mock_http.apost(url, **kwargs)


class _MockHttpClient:
    """Fake httpx.Client that returns canned responses for the mock provider.

    - ``post()`` returns a 200 response with the mock's deterministic JSON.
    - ``fail_next()`` and Exception-valued ``responses`` entries raise in
      the provider's preflight, before the HTTP call.
    - If ``provider.responses["complete"]`` is a ChatResponse or dict,
      the response body carries that data for ``parse_response`` to decode.
    """

    def __init__(self, provider: "MockLLMProvider") -> None:
        self._provider = provider

    def post(self, url: str, **kwargs: Any) -> "httpx.Response":
        return self._dispatch(url, kwargs)

    async def apost(self, url: str, **kwargs: Any) -> "httpx.Response":
        return self._dispatch(url, kwargs)

    def get(self, url: str, **kwargs: Any) -> "httpx.Response":
        return _make_json_response(200, {"data": []})

    def stream(self, method: str, url: str, **kwargs: Any) -> "httpx.Response":
        raise NotImplementedError("streaming not supported by _MockHttpClient")

    def close(self) -> None:
        pass

    def _dispatch(self, url: str, kwargs: dict[str, Any]) -> "httpx.Response":
        """Return a canned response based on the URL and provider state."""
        payload = kwargs.get("json", {})

        if "complete" in url:
            return self._complete_response(payload)
        if "embed" in url:
            return self._embed_response(payload)
        # Default: empty 200.
        return _make_json_response(200, {})

    def _complete_response(self, payload: dict[str, Any]) -> "httpx.Response":
        """Build a canned response for complete() calls."""
        # The callable's one-shot dict result rides here
        # (side-channel); consume and clear it. The responses dict
        # itself is never touched by the mock.
        shot = self._provider._take_call_result("complete")
        if shot is not None:
            canned = shot
        else:
            canned = self._provider.responses.get("complete")
        if isinstance(canned, ChatResponse):
            # Serialize the ChatResponse into JSON for parse_response.
            # The typed reasoning/stop faces ride the wire too: the
            # mock stands in for real providers, so a canned response
            # carrying them must survive its own round-trip.
            body = {
                "_mock_chat_response": True,
                "text": canned.text,
                "model": canned.model,
                "provider": canned.provider,
                "usage": canned.usage,
                "finish_reason": canned.finish_reason,
                "reasoning": canned.reasoning,
                "reasoning_info": (
                    dataclasses.asdict(canned.reasoning_info)
                    if canned.reasoning_info is not None
                    else None
                ),
                "stop_details": canned.stop_details,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "provider_data": tc.provider_data,
                        "truncated": tc.truncated,
                    }
                    for tc in canned.tool_calls
                ],
                "raw": canned.raw,
            }
            return _make_json_response(200, body)
        if isinstance(canned, dict):
            # Dict shorthand — pass through, serializing any ToolCall objects.
            canned_copy = dict(canned)
            if "tool_calls" in canned_copy:
                canned_copy["tool_calls"] = [
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "provider_data": tc.provider_data,
                        "truncated": tc.truncated,
                    }
                    if hasattr(tc, "id") and hasattr(tc, "name")
                    else tc
                    for tc in canned_copy["tool_calls"]
                ]
            return _make_json_response(200, {"_mock_chat_dict": True, **canned_copy})
        # Default deterministic response.
        model = payload.get("model", "unknown")
        messages = payload.get("messages", [])
        prompt = self._provider._first_user_text_from_payload(messages)
        body = _default_complete_body(model, prompt)
        return _make_json_response(200, body)

    def _embed_response(self, payload: dict[str, Any]) -> "httpx.Response":
        """Build a canned response for embed() calls."""
        # Same side-channel law as _complete_response.
        shot = self._provider._take_call_result("embed")
        if shot is not None:
            canned = shot
        else:
            canned = self._provider.responses.get("embed")
        # A callable entry is resolved by the provider preflight;
        # if one is still here (None fallthrough), skip it and
        # serve the default vectors.
        if canned is not None and not callable(canned):
            return _make_json_response(200, {"_mock_embed_canned": True, "vectors": canned})
        # Default deterministic embedding.
        texts = payload.get("input", [])
        dim = self._provider.embed_dim

        def _stable(text: str) -> float:
            h = hashlib.sha256(text.encode("utf-8")).digest()
            return (h[0] % 100) / 100.0

        vectors = [[_stable(t)] * dim for t in texts]
        body = {"_mock_embed_default": True, "vectors": vectors}
        return _make_json_response(200, body)


def _mock_wire(value: Any) -> Any:
    """The payload's wire shape: a dataclass-typed control (Tool,
    ToolChoice, ResponseSchema) serializes through asdict so the
    mocked wire stays JSON-safe; plain values ride unchanged."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, list):
        return [_mock_wire(v) for v in value]
    if isinstance(value, dict):
        return {k: _mock_wire(v) for k, v in value.items()}
    return value



def _mock_build_payload(
    model: str,
    messages: list[Message],
    *,
    options: dict[str, Any] | None = None,
    format_schema: dict[str, Any] | None = None,
    tools: list[Any] | None = None,
    tool_choice: Any = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    reasoning: Any = None,
    output_cap: int | None = None,
    model_info: Any = None,
) -> dict[str, Any]:
    """Build the mock request payload (echoes model + messages)."""
    # Convert messages to plain dicts so the mock HTTP client can
    # extract the prompt text.
    msg_list = []
    for m in messages:
        if isinstance(m.content, str):
            msg_list.append({"role": m.role.value, "content": m.content})
        else:
            # For list content, just grab text blocks.
            texts = [b.text for b in m.content if hasattr(b, "text") and b.text]
            msg_list.append({"role": m.role.value, "content": "\n".join(texts)})
    payload: dict[str, Any] = {"model": model, "messages": msg_list}
    # The mock payload echoes the completion controls it was
    # handed (a scripted test can assert the engine forwarded
    # them instead of inferring a drop from a missing key).
    if options is not None:
        payload["options"] = options
    if format_schema is not None:
        payload["format_schema"] = _mock_wire(format_schema)
    if tools is not None:
        payload["tools"] = _mock_wire(tools)
    if tool_choice is not None:
        payload["tool_choice"] = _mock_wire(tool_choice)
    if seed is not None:
        payload["seed"] = seed
    if stop is not None:
        payload["stop"] = stop
    if reasoning is not None:
        payload["reasoning"] = reasoning
    if output_cap is not None:
        payload["output_cap"] = output_cap
    if model_info is not None:
        payload["model_info"] = _mock_wire(model_info)
    return payload


def _normalize_mock_usage(usage: dict[str, Any] | None) -> dict[str, Any] | None:
    """Ensure the mock usage dict has all extended fields (spec 104).

    The canonical key set comes from the shared ``empty_usage``
    helper (the OpenAI family's shape home) instead of a hand-built
    copy of the same 5 keys."""
    if usage is None:
        return None
    normalized = empty_usage()
    for key in normalized:
        normalized[key] = usage.get(key)
    return normalized


def _mock_parse_complete(
    provider_key: str, model: str, data: dict[str, Any]
) -> ChatResponse:
    """Parse the mock's canned JSON into a ChatResponse."""
    def _mock_tool_call_from_wire(tc: dict[str, Any]) -> "ToolCall":
        """Rebuild one canned tool-call dict with the FULL ToolCall
        contract: provider_data and truncated ride the wire round-trip
        (the asdict face serializes them, this rebuild keeps them), so a
        scripted tool call re-raises exactly what the caller scripted --
        the provider_data echo on the next turn and the truncation
        bookkeeping both survive the mock's HTTP round trip."""

        return ToolCall(
            id=tc.get("id", ""),
            name=tc.get("name", ""),
            arguments=tc.get("arguments", {}),
            provider_data=tc.get("provider_data"),
            truncated=tc.get("truncated", False),
        )
    def _mock_reasoning_info_from_wire(raw: Any) -> "ReasoningInfo":
        """Rebuild one scripted reasoning-info dict into the typed row.

        The rebuild's typed face: a non-mapping script or an
        unknown field must not escape the LLMKit hierarchy as a
        bare TypeError/ValueError -- the same malformed-script law
        the tool-call rebuild's callers read. Field VALUE types are
        not validated here: the rows are frozen dataclasses, and a
        wrong-typed value rides the typed row into the consumer's
        own reads (the script author's face, pinned by the canned
        round-trip).
        """
        from llmkit.errors import LLMKitRequestError

        if not isinstance(raw, dict):
            raise LLMKitRequestError(
                f"scripted reasoning_info must be a mapping, got "
                f"{type(raw).__name__}")
        try:
            return ReasoningInfo(**raw)
        except (TypeError, ValueError) as e:
            raise LLMKitRequestError(
                f"scripted reasoning_info rejected: {e}") from e

    if data.get("_mock_chat_response"):
        # The rebuild carries the FULL ToolCall contract off the wire:
        # provider_data and truncated survive the asdict round-trip.
        tool_calls = [
            _mock_tool_call_from_wire(tc)
            for tc in data.get("tool_calls", [])
        ]
        raw_reasoning_info = data.get("reasoning_info")
        return ChatResponse(
            text=data.get("text", ""),
            raw=data.get("raw", {}),
            model=data.get("model", model),
            provider=data.get("provider", provider_key),
            usage=_normalize_mock_usage(data.get("usage")),
            finish_reason=data.get("finish_reason"),
            reasoning=data.get("reasoning"),
            reasoning_info=(
                _mock_reasoning_info_from_wire(raw_reasoning_info)
                if raw_reasoning_info is not None
                else None
            ),
            stop_details=data.get("stop_details"),
            tool_calls=tool_calls,
        )
    if data.get("_mock_chat_dict"):
        from llmkit.types import ToolCall as _TC

        raw_tcs = data.get("tool_calls", [])
        tool_calls = []
        for tc in raw_tcs:
            if isinstance(tc, _TC):
                tool_calls.append(tc)
            elif isinstance(tc, dict):
                # Same full-contract rebuild as the asdict face.
                tool_calls.append(_mock_tool_call_from_wire(tc))
        return ChatResponse(
            text=str(data.get("text", "")),
            raw=data.get("raw", {}),
            model=data.get("model", model),
            provider=provider_key,
            usage=_normalize_mock_usage(data.get("usage")),
            finish_reason=data.get("finish_reason"),
            reasoning=data.get("reasoning"),
            reasoning_info=(
                _mock_reasoning_info_from_wire(data["reasoning_info"])
                if data.get("reasoning_info") is not None
                else None
            ),
            stop_details=data.get("stop_details"),
            tool_calls=tool_calls,
        )
    # Default deterministic.
    return ChatResponse(
        text=data.get("text", ""),
        raw={},
        model=data.get("model", model),
        provider=provider_key,
        usage=_normalize_mock_usage(data.get("usage")),
        finish_reason=data.get("finish_reason", "stop"),
        tool_calls=[],
    )


def _mock_build_embed_payload(model: str, texts: list[str]) -> dict[str, Any]:
    """Build the mock embed request payload."""
    return {"model": model, "input": texts}


def _mock_parse_embed(
    provider_key: str, model: str, data: dict[str, Any]
) -> list[list[float]]:
    """Parse the mock's canned embed JSON into a list of vectors.

    Malformed scripted vectors refuse typed: a non-list ``vectors``,
    a non-numeric row element, or a non-iterable row
    (plain ``list(map(float, ...))`` escapes as bare TypeError) —
    the same boundary law the real providers' parsers read."""
    vectors = data.get("vectors", [])
    if not isinstance(vectors, list):
        raise LLMKitRequestError(
            f"mock embed response: 'vectors' must be a list; got "
            f"{type(vectors).__name__}"
        )
    out: list[list[float]] = []
    for row in vectors:
        if not isinstance(row, (list, tuple)):
            raise LLMKitRequestError(
                f"mock embed response: each 'vectors' row must be a "
                f"list of numbers; got {type(row).__name__}"
            )
        try:
            out.append([float(x) for x in row])
        except (TypeError, ValueError) as e:
            raise LLMKitRequestError(
                f"mock embed response: 'vectors' rows must contain "
                f"numbers ({e})"
            ) from e
    return out
