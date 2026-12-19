"""Model parsing helper — delegates to the public llmkit.parse_model."""

from __future__ import annotations

import sys

from llmkit import LLMKitRequestError, parse_model

# Legacy sampling keys dropped on models that reject them (the same set
# the provider's pre-flight refuses).
_DEPRECATED_SAMPLING_KEYS = ("temperature", "top_p", "top_k")


def parse_provider_model(model_string: str) -> tuple[str, str]:
    """Split a ``provider/model`` string. Returns ``("", "")`` on bad input.

    The silent wrapper over :func:`parse_provider_model_with_reason`:
    callers that only need the pair read this; surfacing the refusal's
    reason is the reason-twin's job. The silent fallback is the
    designed CLI contract (pinned); a raising default is a design
    change, banked for the operator.
    """
    pair, _reason = parse_provider_model_with_reason(model_string)
    return pair


def parse_provider_model_with_reason(
    model_string: str,
) -> tuple[tuple[str, str], str]:
    """Split a ``provider/model`` string, with the refusal's reason
    beside the pair: ``(("provider", "model"), "")`` on success,
    ``(("", ""), reason)`` on bad input. The one live parse face;
    the plain wrapper carries the silent contract for callers that
    only need the pair.
    """
    try:
        return parse_model(model_string), ""
    except LLMKitRequestError as e:
        return ("", ""), str(e)


def provider_for_model(model_string: str) -> str:
    """Return the provider key for a ``provider/model`` string, or empty string."""
    p, _ = parse_provider_model(model_string)
    return p


def temperature_deprecated(model_string: str) -> bool:
    """True when the resolved model rejects the legacy sampling params.

    Data-driven: reads ``prefixes.sampling_deprecated`` from the
    anthropic model data (the same boundary-safe prefix set the
    provider's pre-flight uses), so adding a model family is a data
    edit, not a code edit.

    Reads ``False`` for non-anthropic models and unparseable model
    strings (the parser's silent fallback). A failed data load does
    NOT read False: :class:`LLMKitConfigurationError` propagates from
    the lookup -- the provider's own pre-flight remains the hard
    backstop for every face that reaches a provider.
    """
    provider, model_id = parse_provider_model(model_string)
    if provider != "anthropic":
        return False
    # get_lookup lives at llmkit.model_info (public to the CLI layer, which may not
    # import model_resolve). Documented single-door exception (spec 050 pin allowlist).
    from llmkit.model_info import get_lookup

    return get_lookup("anthropic").flag(model_id, "sampling_deprecated")


def guard_sampling_params(
    options: dict[str, object], model_string: str
) -> dict[str, object]:
    """Drop ``temperature`` (and friends) on models that reject it.

    The CLI help text promises "the CLI will refuse to send it on
    those models"; before this guard the refusal only surfaced as a
    :class:`LLMKitNotSupportedError` mid-turn from the provider pre-flight.
    When the resolved model is anthropic and in the
    ``sampling_deprecated`` prefix set, the deprecated sampling keys
    are removed from ``options`` with a single stderr note so the
    turn proceeds on the model's own defaults. Returns ``options``
    (mutated in place) for chaining.
    """
    if not temperature_deprecated(model_string):
        return options
    dropped = [k for k in _DEPRECATED_SAMPLING_KEYS if k in options]
    if not dropped:
        return options
    for k in dropped:
        del options[k]
    print(
        f"Note: dropping {'/'.join(dropped)} -- deprecated on "
        f"Anthropic's 4.7+/5.x model line ({model_string}); the model "
        f"picks its own sampling defaults.",
        file=sys.stderr,
    )
    return options
