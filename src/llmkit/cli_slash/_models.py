"""Model/provider slash-command handlers.

Handlers that query or switch models and providers: /model, /models,
/providers, /caps, /ping. The facade is ``cli_slash/__init__.py``.

Note: ``check_model_capability`` is deliberately referenced through
the facade module (``_cli_slash``) instead of imported here, so that
``monkeypatch.setattr("llmkit.cli_slash.check_model_capability", ...)``
keeps working -- the handler resolves the name on the facade at call
time.
"""

from __future__ import annotations

import llmkit.cli_slash as _cli_slash
from llmkit import COMPLETE_CAPABILITY, LLMKitError
from llmkit.cli_helpers.capability import (
    capabilities_lines,
    chat_unsuitable_tag,
)
from llmkit.cli_helpers.model_parsing import (
    parse_provider_model_with_reason,
)
from llmkit.cli_helpers.provider_listing import provider_entry_lines
from llmkit.cli_state import ReplState, SlashResult, require_client


def _cmd_model(state: ReplState, rest: str) -> SlashResult:
    """/model PROVIDER/MODEL -- switch model, roll back on capability reject."""
    # The dispatcher's split(maxsplit=1) leaves a leading space in
    # ``rest`` ("/model   ollama/foo" -> " ollama/foo") and any trailing
    # spaces intact. A trailing space made the model string "foo " and
    # failed the capability check. Strip like the other handlers.
    rest = rest.strip()
    if not rest:
        return SlashResult.ok(["Usage: /model PROVIDER/MODEL"])
    if "/" not in rest:
        return SlashResult.ok([
            f"Error: model {rest!r} has no provider prefix; "
            f"expected 'provider/model'"
        ])
    provider_part, model_part = rest.split("/", 1)
    if not provider_part or not model_part:
        return SlashResult.ok([
            f"Error: model {rest!r} has an empty provider or model "
            f"part; expected 'provider/model' with both non-empty."
        ])
    # Capture the previous model before mutating so the
    # rollback on a failed capability check is a clean restore.
    #
    # Check-then-invalidate: don't touch either provider's cache
    # until we know we're committing to the switch. On rollback,
    # state.model is the only thing that needs to revert.
    prev_model = state.model
    client = state.client
    new_provider_key = provider_part
    if client is not None:
        # Check-then-commit: run the capability check
        # against `rest` BEFORE assigning state.model (a
        # mutate-before-check order would leave state.model pointing
        # at a never-accepted model if check_model_capability raised).
        # A slash command must never kill the REPL: if the capability
        # check raises an unexpected exception (an ImportError from a
        # missing optional dep, a provider-side bug), surface it as a
        # friendly error instead of propagating it out of
        # handle_slash_command.
        try:
            ok, reason = _cli_slash.check_model_capability(
                rest, COMPLETE_CAPABILITY, client
            )
        except Exception as e:
            return SlashResult.ok([
                f"Error: capability check failed: "
                f"{type(e).__name__}: {e}"
            ])
        if not ok:
            # Roll back to the previously-active model.
            # Neither provider's cache was touched, so no
            # restore is needed.
            state.model = prev_model
            return SlashResult.ok([f"Error: {reason}"])
    # Capability check passed (or no client to check): the cache
    # invalidation rides FIRST -- a raise in the provider swap must
    # not leave the REPL on a new model with a stale old-provider
    # cache (the commit-after-effect pattern). Then the commit.
    if client is not None and hasattr(client, "invalidate_provider"):
        client.invalidate_provider(new_provider_key)
    state.model = rest
    return SlashResult.ok([f"Model set to: {rest}"])


def _cmd_models(state: ReplState, rest: str) -> SlashResult:
    """/models [PROVIDER] -- list models (active provider, or PROVIDER)."""
    resolved = require_client(state, "list models")
    if isinstance(resolved, SlashResult):
        return resolved
    client = resolved
    provider_override = rest.strip() or None
    if provider_override:
        provider_key = provider_override
    else:
        (provider_key, _mid), _parse_reason = parse_provider_model_with_reason(
            state.model)
    if not provider_key:
        _hint = f" ({_parse_reason})" if _parse_reason else ""
        return SlashResult.ok([
            f"Error: cannot infer provider from model {state.model!r}"
            f"{_hint}; pass one explicitly: '/models <provider>'"
        ])
    try:
        full = client.list_models_full(provider=provider_key)
        # list_models_full may return a single-use iterator; the
        # result is consumed twice below (the len() header and the
        # listing loop) -- materialize once, up front.
        full = list(full)
    except LLMKitError as e:
        return SlashResult.ok([f"Error: {type(e).__name__}: {e}"])
    except ValueError as e:
        return SlashResult.ok([f"Error: {e}"])
    lines: list[str] = []
    if provider_override:
        lines.append(f"Provider: {provider_key} (requested)")
        lines.append(f"Models ({len(full)}):")
        for m in full:
            tag = chat_unsuitable_tag(m.capabilities)
            lines.append(f"  {m.id}{tag}")
    else:
        lines.append(f"Provider: {provider_key}")
        lines.append(f"Models ({len(full)}):")
        current = state.model.split("/", 1)[-1]
        for m in full:
            tag = chat_unsuitable_tag(m.capabilities)
            if m.id == current:
                lines.append(f"  * {m.id}  (active){tag}")
            else:
                lines.append(f"  {m.id}{tag}")
    return SlashResult.ok(lines)


def _cmd_providers(_state: ReplState, _rest: str) -> SlashResult:
    """/providers -- list registered providers."""
    return SlashResult.ok(["Providers:", *provider_entry_lines()])


def _cmd_caps(state: ReplState, _rest: str) -> SlashResult:
    """/caps -- capabilities of the current model."""
    resolved = require_client(state, "list capabilities")
    if isinstance(resolved, SlashResult):
        return resolved
    client = resolved
    (provider_key, model_name), parse_reason = (
        parse_provider_model_with_reason(state.model))
    if not provider_key or not model_name:
        reason = f" ({parse_reason})" if parse_reason else ""
        return SlashResult.ok([
            f"Error: cannot infer model from {state.model!r}{reason}; "
            f"expected 'provider/model'"
        ])
    try:
        # list_models_full may return a single-use iterator; the
        # match below consumes it once -- materialize INSIDE the
        # try so a transport error raised during iteration stays in
        # this handler's typed catch (the same face /models
        # materializes).
        entries = list(client.list_models_full(provider=provider_key))
    except LLMKitError as e:
        return SlashResult.ok([f"Error: {type(e).__name__}: {e}"])
    except ValueError as e:
        # A provider ValueError must not escape the dispatcher and
        # terminate the REPL with a traceback; /models and /ping catch
        # it too.
        return SlashResult.ok([f"Error: {e}"])
    match = next((e for e in entries if e.id == model_name), None)
    if match is None:
        return SlashResult.ok([
            f"Model {model_name!r} not found in {provider_key!r}'s "
            f"capabilities response (the model may be deprecated or "
            f"your account may not have access to it)."
        ])
    # All output flows through the SlashResult messages list (never a
    # direct stderr write): the dispatcher writes the lines after the
    # handler returns, so stderr-capturing tests still see the output.
    return SlashResult.ok(capabilities_lines(match))


def _cmd_ping(state: ReplState, rest: str) -> SlashResult:
    """/ping [PROVIDER] -- health check."""
    resolved = require_client(state, "ping")
    if isinstance(resolved, SlashResult):
        return resolved
    target = rest.strip() or None
    try:
        result = resolved.ping(provider=target)
    except LLMKitError as e:
        # An unguarded /ping typo (unknown provider, no provider configured) would
        # otherwise propagate through handle_slash_command and kill the REPL.
        return SlashResult.ok([f"Error: {type(e).__name__}: {e}"])
    if result.ok:
        return SlashResult.ok([
            f"ping ok: {result.latency_ms:.0f}ms, "
            f"{result.model_count} model(s)"
        ])
    return SlashResult.ok([f"ping failed: {result.error}: {result.error_obj}"])