"""Reasoning-level resolver.

``resolve_reasoning(provider, model, level, model_info)`` -- pure in its
arguments: bundled blocks come from process data, never a fetch.
turns the normalized request (``"off" | "on" | "max"`` or the explicit
dict layer) into the provider-native setting.

The mapping lives in the bundled model data (spec 050/110, schema 4): a
row's ``reasoning_profile`` names a profile in the file's top-level
``reasoning`` block, which also holds the native effort/budget templates.
A row without a profile falls to the block's ``default_profile`` (ollama
only); otherwise the request is refused -- no guessing rung. No network
when ``model_info`` is supplied: omit it and the ladder's live step may
run on the fallback (a fetch, exactly like resolve()).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitNotSupportedError,
    LLMKitRequestError,
)

if TYPE_CHECKING:
    from llmkit.model_info_parse import ModelInfo

_LEVELS = ("off", "on", "max")
# The explicit dict layer accepts exactly one of these keys.
_DICT_LAYER_KEYS = ("effort", "budget_tokens")


@dataclass(frozen=True)
class ResolvedReasoning:
    """What a normalized reasoning request means for one provider/model.

    ``rung`` follows the ReasoningInfo vocabulary: the answering row's
    provenance source (``ModelInfo.source``; a consumer rung rides it
    when a consumer file supplied the row) when a data row answered,
    or the literal "provider" when the provider's own built-in
    default profile answered.
    """

    requested: str | dict[str, Any]
    native: dict[str, Any]
    exact: bool
    rung: str
    warning: str | None = None


def _substitute(template: Any, key: str, value: Any) -> Any:
    """Deep-copy *template*, replacing the placeholder string ``$key``.

    Recurses dicts AND lists -- a template may carry the placeholder
    at any depth of a JSON-shaped native template.
    """
    if isinstance(template, dict):
        return {k: _substitute(v, key, value) for k, v in template.items()}
    if isinstance(template, list):
        return [_substitute(v, key, value) for v in template]
    if template == f"${key}":
        return value
    return copy.deepcopy(template)


def _require_native_dict(
    provider: str, model: str, native: Any, face: str,
) -> "dict[str, Any]":
    """Return *native* as a dict; any other shape refuses typed."""
    if not isinstance(native, dict):
        # A malformed bundle (native: "some_string") would surface
        # AttributeError/TypeError deep past resolution when the
        # provider adapter iterates the payload: the bundle face
        # refuses at the resolver, not at the wire.
        raise LLMKitConfigurationError(
            f"{provider}/{model} reasoning {face} must produce a dict, "
            f"got {type(native).__name__}")
    return native


def _refuse(provider: str, hint: str) -> LLMKitNotSupportedError:
    return LLMKitNotSupportedError(provider=provider, capability="reasoning", hint=hint)


def _profile_for(
    provider: str, model: str, info: "ModelInfo | None",
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """(block, profile, rung) for the model, or refuse."""
    # lazy: defers the model_resolve import to first reasoning use.
    from llmkit.model_resolve import reasoning_block

    block = reasoning_block(provider)
    if block is None:
        raise _refuse(provider, f"the {provider} provider does not support reasoning")
    if not isinstance(block, dict):
        # A malformed bundle (non-mapping reasoning block) would
        # crash the reads below as a bare AttributeError: the
        # data-contract face, typed, before any read touches the
        # block -- shipped or overlaid.
        raise LLMKitConfigurationError(
            f"the {provider} reasoning block must be a mapping, "
            f"got {type(block).__name__}")
    consumer_block = (
        info.consumer_reasoning_block
        if info is not None and info.consumer_reasoning_block else None
    )
    if consumer_block is not None:
        # The consumer block SHADOWS shipped profile names (spec 050
        # consumer face): its profiles overlay the shipped block's,
        # and its other top-level keys (default_profile, templates)
        # win when the consumer file declares them. The shipped block
        # stays the fallback for everything the file leaves
        # undeclared. The overlay is a fresh dict: neither input is
        # mutated.
        block = {
            **block,
            **{
                key: value
                for key, value in consumer_block.items()
                if key != "profiles"
            },
            "profiles": {
                **(block.get("profiles") or {}),
                **(consumer_block.get("profiles") or {}),
            },
        }
    name = info.reasoning_profile if info is not None else None
    rung = (info.source or "bundled") if (info is not None and name) else "provider"
    if name is None:
        name = block.get("default_profile")
        rung = "provider"
    if name is None:
        raise _refuse(
            provider,
            f"no reasoning profile for {provider}/{model}: add a row with "
            "'reasoning_profile' (bundled or consumer data)")
    profiles = block.get("profiles")
    profile = profiles.get(name) if isinstance(profiles, dict) else None
    if profile is not None and not isinstance(profile, dict):
        # The row names a profile whose value is not a mapping.
        raise LLMKitConfigurationError(
            f"reasoning profile {name!r} for {provider}/{model} is not a "
            "mapping: the data row's profile value is malformed")
    if profile is None:
        # A data-contract failure: the row names a profile the block
        # does not carry. Typed per the taxonomy (bad data, not a
        # bad caller argument).
        raise LLMKitConfigurationError(
            f"reasoning profile {name!r} for {provider}/{model} is missing "
            "from the provider's reasoning block: the data row names a "
            "profile that does not exist")
    return block, profile, rung


def resolve_reasoning(
    provider: str, model: str, level: str | dict[str, Any] | None,
    model_info: "ModelInfo | None" = None,
) -> ResolvedReasoning | None:
    """Resolve *level* for *provider*/*model* to the native setting.

    ``None`` (unset) returns ``None``: send nothing, take the provider's
    default. Bools are refused. A provider with no reasoning block (mock,
    onnx, stub, unknown) or a model with no profile raises
    :class:`LLMKitNotSupportedError`. *model_info* is the client-resolved
    row; when None the one ladder is consulted via ``resolve()``. The
    model argument may carry a ``provider/`` prefix: it is stripped
    before the ladder consult, which matches the id as served first
    and the lowercased form as the fallback (the call already knows
    its provider; the prefixed form is accepted, never rejected).
    """
    if level is None:
        return None
    if isinstance(level, bool):
        raise LLMKitRequestError(
            "reasoning must be 'off' | 'on' | 'max' or a dict "
            "({'effort': ...} / {'budget_tokens': ...}); the bool form is "
            "not accepted")
    if isinstance(level, str):
        if level not in _LEVELS:
            raise LLMKitRequestError(
                f"reasoning level {level!r} is not one of {list(_LEVELS)}; "
                "native level names go through the dict form "
                "({'effort': ...})")
    elif isinstance(level, dict):
        if len(level) != 1 or next(iter(level)) not in _DICT_LAYER_KEYS:
            raise LLMKitRequestError(
                "reasoning dict must have exactly one key: 'effort' or "
                f"'budget_tokens', got {sorted(level)}")
    else:
        raise LLMKitRequestError(
            f"reasoning must be a str or dict, got {type(level).__name__}")

    if model.lower().startswith(f"{provider}/"):
        model = model[len(provider) + 1:]
    if model_info is None:
        from llmkit.model_resolve import resolve
        model_info = resolve(provider, model)
        if model_info is None:
            model_info = resolve(provider, model.lower())
    block, row, rung = _profile_for(provider, model, model_info)

    if isinstance(level, str):
        entry = row.get(level)
        if entry is None:
            # Per-call face: the caller chose a level the profile does
            # not list -- the same input-error class the effort path
            # refuses below.
            raise LLMKitRequestError(
                f"reasoning={level!r} is not offered for {provider}/{model} "
                f"(rung {rung})")
        if not isinstance(entry, dict) or "native" not in entry or "exact" not in entry:
            # Shape failure in the data itself: nothing the caller can
            # influence -- LLMKitConfigurationError per the taxonomy.
            raise LLMKitConfigurationError(
                f"{provider}/{model} profile data carries a malformed "
                f"{level!r} entry: expected 'native' and 'exact'")
        native = _require_native_dict(
            provider, model, copy.deepcopy(entry["native"]),
            f"{level!r} entry")
        exact = bool(entry["exact"])
        warning = None
        if not exact:
            warning = (f"reasoning={level!r} on {provider}/{model} is "
                       f"DEGRADED (rung {rung}): sent {native}")
        return ResolvedReasoning(level, native, exact, rung, warning)

    key, value = next(iter(level.items()))
    if key == "effort":
        levels = row.get("levels", [])
        if not isinstance(levels, list):
            raise LLMKitConfigurationError(
                f"{provider}/{model} reasoning data carries a malformed "
                f"'levels' row: expected a list, got {type(levels).__name__}")
        if not isinstance(value, str) or value not in levels:
            # A malformed per-call request value, not a missing
            # capability: LLMKitRequestError per the taxonomy (the
            # provider may fully support reasoning; a wrong effort
            # string is the caller's input bug).
            raise LLMKitRequestError(
                f"effort {value!r} is not listed for {provider}/{model} "
                f"(rung {rung}); listed: {levels}")
        template = block.get("effort_template")
        if template is None:
            raise LLMKitConfigurationError(
                f"{provider}/{model} reasoning data carries no "
                f"effort_template for the effort form")
        native = _require_native_dict(
            provider, model, _substitute(template, "effort", value),
            "effort_template")
        return ResolvedReasoning(dict(level), native, True, rung)

    # budget_tokens
    if not row.get("budget"):
        raise _refuse(
            provider,
            f"budget_tokens is not offered for {provider}/{model} "
            f"(rung {rung})")
    if isinstance(value, bool) or not isinstance(value, int):
        raise LLMKitRequestError(
            f"budget_tokens must be an int, got {type(value).__name__}")
    minimum = block.get("budget_min", 0)
    if isinstance(minimum, bool) or not isinstance(minimum, (int, float)):
        raise LLMKitConfigurationError(
            f"{provider}/{model} reasoning data carries a non-numeric "
            f"budget_min {minimum!r}")
    if value < minimum:
        raise LLMKitRequestError(
            f"budget_tokens {value} is below the {provider} minimum {minimum}")
    template = block.get("budget_template")
    if template is None:
        raise LLMKitConfigurationError(
            f"{provider}/{model} reasoning data carries no "
            f"budget_template for the budget form")
    native = _require_native_dict(
        provider, model, _substitute(template, "budget", value),
        "budget_template")
    return ResolvedReasoning(dict(level), native, True, rung)


__all__ = ["ResolvedReasoning", "resolve_reasoning"]
