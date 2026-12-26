"""The default output cap: EVERY provider always sends one. Order: bundle value, then calculated, then
the provider fallthrough; always an int. Built on ``llmkit.model_info`` (rows) and
``llmkit.model_resolve`` (the ladder).

``default_output_cap`` resolves through the ladder's local rungs
only (``resolve()`` runs with no fetch hook and no consumer data
supplied, so the consumer rung cannot fire from this door: bundled
rows, then the provider fallthrough -- no network fetch happens
here; the bundled file ships in the wheel). Payload builders wanting
the live row's cap resolve the row first (fetch hook wired) and call
:func:`output_cap_for`.
"""

from __future__ import annotations

import dataclasses

from llmkit.model_info_parse import ModelInfo
from llmkit.model_info import get_lookup
from llmkit.model_resolve import resolve


# ---------------------------------------------------------------------------
# The default output cap: EVERY provider always sends one.
# Order: bundle value (highest) > calculated > provider fallthrough; always an int.
# ---------------------------------------------------------------------------
# The calculated cap's floor: no request ships fewer completion
# tokens than this (a tinier cap starves the completion itself).
# The floor names the requested default, not a hard invariant:
# the half-window clamp (the spec-050 formula) can land below it
# on windows under 2*floor.
FLOOR_TOKENS = 4096


# The calculated cap's ceiling: the upper sanity bound on the
# 10%-of-window arithmetic for very large windows.
CEILING_TOKENS = 32768


# Thinking tokens count against the cap on every provider: a small cap on a
# thinking model returns empty text, so thinking rows get a higher floor.
THINKING_FLOOR_TOKENS = 16384


LAST_RESORT_TOKENS = 8192  # only when a bundle declares no fallthrough_max_tokens


# calc_output_cap policy divisors: the calculated cap is a tenth of the
# window, never above half the window (integer division by each divisor).
WINDOW_CAP_DIVISOR = 10


HALF_WINDOW_DIVISOR = 2


# OutputCap.source vocabulary (one home): where a resolved cap came from.
CAP_SOURCE_BUNDLE = "bundle"


CAP_SOURCE_CALCULATED = "calculated"


CAP_SOURCE_FALLTHROUGH = "fallthrough"


@dataclasses.dataclass(frozen=True)
class OutputCap:
    """A resolved default output cap and where it came from."""

    tokens: int
    source: str  # one of the CAP_SOURCE_* constants


def calc_output_cap(
    context_window: int | None, *, thinking: bool = False, max_output: int | None = None,
) -> int | None:
    """min(known output limit, max(floor, min(ceiling, 10% of window))), never above half
    the window. None when the window is unknown."""
    if not context_window or context_window <= 0:
        # An unknown-shaped window (None, zero, negative) is the
        # None face, same as absent: the conjunction below is what
        # actually refuses the negative (the `not` guard alone
        # would let it through), and the half-window clamp would
        # drag the cap to a negative.
        return None
    floor = THINKING_FLOOR_TOKENS if thinking else FLOOR_TOKENS
    cap = max(floor, min(CEILING_TOKENS, context_window // WINDOW_CAP_DIVISOR))
    cap = min(cap, context_window // HALF_WINDOW_DIVISOR)
    if max_output is not None:
        cap = min(cap, max_output)
    # A tiny window floors the fractions to 0; the smallest honest
    # cap is 1 token, never 0 (a zero cap refuses every call).
    return max(cap, 1)


def output_cap_for(provider: str, info: ModelInfo | None) -> OutputCap:
    """The default output cap for a resolved row: bundle > calculated > fallthrough.
    Every auto face clamps to the row's known output limit when a row resolves;
    the no-info fallthrough rides the provider default alone. An auto cap that
    overshoots the model's real ceiling dies as a provider 400, never a silent
    cap."""
    if info is not None:
        _max_out = info.max_output_tokens
        if info.default_max_tokens is not None:
            # The bundled value obeys the same window law as the
            # calculated cap -- two clamps in order: never above
            # half the window, never above the row's known output
            # limit. A bundle/consumer row could otherwise carry
            # an impossible cap.
            bundled = info.default_max_tokens
            if info.context_window and info.context_window > 0:
                # A non-positive window is the unknown face here as
                # in calc_output_cap: the clamp would drag the
                # bundled cap negative.
                bundled = min(
                    bundled, info.context_window // HALF_WINDOW_DIVISOR
                )
            if _max_out is not None:
                bundled = min(bundled, _max_out)
            # The floor law, on the bundled arm too: a tiny window
            # floors the half-window fraction to 0 and a zero cap
            # would refuse every call.
            bundled = max(bundled, 1)
            return OutputCap(bundled, CAP_SOURCE_BUNDLE)
        calc = calc_output_cap(
            info.context_window,
            thinking=bool(info.capabilities.get("thinking")),
            max_output=info.max_output_tokens,
        )
        if calc is not None:
            return OutputCap(calc, CAP_SOURCE_CALCULATED)
        # No window to calculate from: clamp the provider
        # fallthrough the same way when the row knows its limit.
        # An unknown key reads the fallthrough (cap machinery on the
        # per-call path: the completion-never-fails law owns this
        # face; the strict unknown-key door is the public get_lookup).
        fall = get_lookup(provider, allow_unknown=True).fallthrough_max_tokens()
        fall = fall if fall is not None else LAST_RESORT_TOKENS
        if _max_out is not None:
            fall = min(fall, _max_out)
        return OutputCap(fall, CAP_SOURCE_FALLTHROUGH)
    fall = get_lookup(provider, allow_unknown=True).fallthrough_max_tokens()
    return OutputCap(
        fall if fall is not None else LAST_RESORT_TOKENS, CAP_SOURCE_FALLTHROUGH
    )


def default_output_cap(provider: str, model_id: str) -> OutputCap:
    """The default output cap for a model id (exact row, else family
    row, else fallthrough). The resolution is pure-local here: no
    fetch hook is wired and no consumer data is supplied, so
    ``resolve()`` reads bundled rows plus the provider fallthrough -- no listing fetch can ride this
    call. Callers wanting the live row's cap resolve the row first
    (fetch hook wired) and call :func:`output_cap_for`."""
    return output_cap_for(provider, resolve(provider, model_id))
