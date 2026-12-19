"""Non-streaming operation orchestration.

The single home for the operation ORCHESTRATION (validate ->
pre-flight -> build payload -> POST -> status check -> parse),
written once, async-shaped.

The only per-transport difference is the HTTP call itself (sync post vs
async apost), so it is injected as an async callable
``post(url, **kwargs) -> httpx.Response``:

- Async callers await the orchestrator directly, passing
  ``transport.apost``.
- Sync callers run the same orchestrator via the ``transport.run_sync``
  bridge (the calling thread's cached Runner), passing
  ``transport.sync_post_coro`` (a
  coroutine wrapper around the sync ``transport.post``).

This is the litellm/langchain pattern: async is the source of truth, sync
is a bridge. The sync path therefore never allocates an async httpx
client -- it injects the sync transport.

The ABC keeps the ``_aop_complete`` / ``_do_complete`` / ``_do_acomplete``
/ ``_aop_embed`` / ``_do_embed`` / ``_do_aembed`` method signatures as
thin delegations: providers and the mock call them on ``self``, and
``T`` (binding each provider's ``parse_response`` return type) stays
parametric on the method.

Import note: :class:`LLMProvider` is imported under ``TYPE_CHECKING``
only, so there is no runtime circular import.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from llmkit.model_info_parse import ModelInfo

from llmkit.errors import (
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.messages import validate_messages

if TYPE_CHECKING:
    from llmkit.messages import Message
    from llmkit.provider import LLMProvider
    from llmkit.types import ResponseSchema, Tool, ToolChoice

# Binds the declared return type of the provider's parse_response callback
# so a provider that returns the wrong type is visible to mypy.
T = TypeVar("T")


async def aop_complete(
    provider: "LLMProvider",
    model: str,
    messages: list["Message"],
    *,
    url: str,
    headers: dict[str, Any],
    build_payload: Callable[..., Any],
    parse_response: Callable[..., T],
    post: Callable[..., Any],
    options: dict[str, Any] | None = None,
    format_schema: dict[str, Any] | ResponseSchema | None = None,
    tools: list["Tool"] | None = None,
    tool_choice: "ToolChoice | str | dict[str, Any] | None" = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    reasoning: str | dict[str, Any] | None = None,
    output_cap: int | None = None,
    model_info: "ModelInfo | None" = None,
    pre_flight: Callable[..., Any] | None = None,
) -> T:
    """Single (async) source of truth for a non-streaming completion.

    ``post`` is an async callable taking ``(url, **kwargs)`` and returning
    an ``httpx.Response`` -- ``transport.apost`` for async callers, or a
    coroutine wrapper around ``transport.post`` for the sync bridge. ``T``
    binds the return type of ``parse_response`` so a wrong-typed provider
    parse is visible to mypy.
    """
    # The single validation point for every non-streaming
    # path. Every provider's complete/acomplete flows through here via
    # _do_complete/_do_acomplete, so this is the single boundary-
    # validation point for every non-streaming path. validate_messages
    # raises LLMKitRequestError, which is non-retryable, so it fires
    # on the first attempt.
    validate_messages(messages)
    if pre_flight is not None:
        # Pass the full first-class call state (seed, stop)
        # so a pre-flight hook sees everything the payload builder sees,
        # and await an async pre_flight -- the orchestrator is async, so
        # an un-awaited coroutine would be silently dropped (validation
        # never ran). The sync bridge runs this on the transport's
        # cached per-thread Runner (transport.run_sync), so awaiting
        # here is safe on both paths.
        # All five state keys forward PER KEY beside the positional
        # six (a per-key bind the hook's signature accepts): an
        # uninspectable callable (signature() raising) keeps the full
        # forward, fail-loud beats a silent drop.
        _kwargs: dict[str, Any] = {
            "seed": seed, "stop": stop,
            "reasoning": reasoning, "output_cap": output_cap,
            "model_info": model_info,
        }
        try:
            _sig = inspect.signature(pre_flight)
        except (TypeError, ValueError):
            _sig = None
        if _sig is not None:
            # Each key binds ALONE beside the positional six: a key the
            # hook's signature accepts rides, a refused key drops, so
            # the final call binds clean.
            _pos = (model, messages, options, format_schema, tools,
                    tool_choice)
            ok_keys: list[str] = []
            for _k in ("seed", "stop", "reasoning", "output_cap",
                       "model_info"):
                try:
                    _sig.bind(*_pos, **{_k: _kwargs[_k]})
                    ok_keys.append(_k)
                except TypeError:
                    pass
            # A key that misses alone gets its co-requirements one
            # joint probe (pairs included): a hook demanding (seed, stop)
            # together forwards the pair, never half of it.
            for _k in ("seed", "stop", "reasoning", "output_cap",
                       "model_info"):
                if _k in ok_keys:
                    continue
                for _j in ("seed", "stop", "reasoning", "output_cap",
                           "model_info"):
                    if _j == _k or _j in ok_keys:
                        continue
                    try:
                        _sig.bind(*_pos, **{_k: _kwargs[_k],
                                            _j: _kwargs[_j]})
                        ok_keys.extend((_k, _j))
                    except TypeError:
                        pass
            _kwargs = {k: _kwargs[k] for k in ok_keys}
        try:
            result = pre_flight(
                model, messages, options, format_schema, tools, tool_choice,
                **_kwargs,
            )
        except TypeError as e:
            # A hook that survives the binding probes but still refuses
            # the six positional call arguments (an unbuildable arity)
            # is bad hook construction, not bad provider wire: refuse
            # typed instead of leaking a raw TypeError.
            raise LLMKitRequestError(
                f"pre_flight hook is not callable with the six positional "
                f"call arguments: {e}"
            ) from e
        if inspect.isawaitable(result):
            await result
    # Reasoning rides ONLY when set -- payload builders
    # (including third-party and test doubles) with older
    # signatures never see the kwarg; ollama's builder accepts it.
    _rkw: dict[str, Any] = {}
    if reasoning is not None:
        _rkw["reasoning"] = reasoning
    # The resolved output cap rides only when the client had one (a bare double never sees it).
    if output_cap is not None:
        _rkw["output_cap"] = output_cap
    # The resolved row rides only when the client had one (same rule as the cap).
    if model_info is not None:
        _rkw["model_info"] = model_info
    payload = build_payload(
        model, messages,
        options=options,
        format_schema=format_schema,
        tools=tools,
        tool_choice=tool_choice,
        seed=seed,
        stop=stop,
        **_rkw,
    )
    resp = await post(url, json=payload, headers=headers)
    if resp.status_code >= 400:
        raise provider.http_error(
            resp, context={"model": model, "options": options or {}}
        )
    data = provider.parse_json(resp)
    result = parse_response(provider.provider_key, model, data)
    if reasoning is not None:
        _attach_reasoning_info(provider.provider_key, model, reasoning, data, result, model_info)
    return result


def _reasoning_tokens(provider_key: str, data: Any) -> int | None:
    """The provider-reported reasoning token count, or None when the
    provider did not report one. Gemini omits
    thoughtsTokenCount when nothing was thought, so absent means 0 there."""
    if not isinstance(data, dict):
        return None
    if provider_key == "anthropic":
        details = (data.get("usage") or {}).get("output_tokens_details") or {}
        val = details.get("thinking_tokens")
    elif provider_key == "openai":
        details = (data.get("usage") or {}).get("completion_tokens_details") or {}
        val = details.get("reasoning_tokens")
    elif provider_key == "openai-responses":
        # The Responses usage carries the same reasoning-token count
        # under the details object its own vocabulary names
        # (output_tokens_details, not the chat wire's
        # completion_tokens_details).
        details = (data.get("usage") or {}).get("output_tokens_details") or {}
        val = details.get("reasoning_tokens")
    elif provider_key == "gemini":
        um = data.get("usageMetadata")
        if not isinstance(um, dict):
            return None
        val = um.get("thoughtsTokenCount", 0)
    else:
        return None
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _attach_reasoning_info(
    provider_key: str, model: str, level: Any, data: Any, result: Any, model_info: Any = None,
) -> None:
    """Stamp requested level, native setting sent, exact flag,
    ladder rung and reasoning token count on the response; a degraded
    level logs a warning (never silent)."""
    from llmkit.diagnostics import log_warning
    from llmkit.reasoning import resolve_reasoning
    from llmkit.types import ReasoningInfo

    resolved = resolve_reasoning(provider_key, model, level, model_info)
    if resolved is None or not hasattr(result, "reasoning_info"):
        return
    if resolved.warning:
        log_warning(resolved.warning)
    result.reasoning_info = ReasoningInfo(
        requested=resolved.requested,
        native=resolved.native,
        exact=resolved.exact,
        rung=resolved.rung,
        tokens=_reasoning_tokens(provider_key, data),
    )


async def aop_embed(
    provider: "LLMProvider",
    model: str,
    texts: list[str],
    *,
    url: str,
    headers: dict[str, Any],
    build_payload: Callable[..., Any],
    parse_response: Callable[..., T],
    post: Callable[..., Any],
    input_type: str | None = None,
) -> T:
    """Single (async) source of truth for a non-streaming embed.

    ``post`` is an async callable ``(url, **kwargs) -> httpx.Response``
    (``transport.apost`` async, a ``transport.post`` wrapper for the sync
    bridge).
    """
    # The no-template-rider law: no template rider accepts input_type
    # (no payload supplier threads it), so carrying a caller-supplied
    # value here would SILENTLY DROP it -- the capability
    # supports_embed_input_type advertises. Refuse typed; the rider's
    # own embed/aembed override is the door.
    if input_type is not None:
        raise LLMKitNotSupportedError(
            provider.provider_key, "embed",
            "no template embed rider; override embed/aembed in the provider",
        )
    payload = build_payload(model, texts)
    resp = await post(url, json=payload, headers=headers)
    if resp.status_code >= 400:
        raise provider.http_error(
            resp, context={"model": model, "options": {}}
        )
    data = provider.parse_json(resp)
    result = parse_response(provider.provider_key, model, data)
    if not isinstance(result, list) or len(result) != len(texts):
        # THE count invariant's enforcement home: a returned/requested
        # mismatch silently mispairs vectors with inputs; a wrapper
        # override that forgets its own check is still covered here.
        raise LLMKitProviderError(
            provider.provider_key, None,
            f"{provider.provider_key} returned "
            f"{len(result) if isinstance(result, list) else type(result).__name__}"
            f" embeddings for {len(texts)} inputs",
        )
    return result