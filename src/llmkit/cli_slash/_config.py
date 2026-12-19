"""Configuration slash-command handlers.

Handlers that toggle or set REPL options: /usage, /cost, /cost-reset,
/timing, /temperature, /max-tokens, /stream. The facade is
``cli_slash/__init__.py``. (/show is an alias for /usage and dispatches
to the same handler via the HANDLERS table.)
"""

from __future__ import annotations

import math

from llmkit.cli_state import ReplState, SlashResult, require_client


def _cmd_usage(state: ReplState, _rest: str) -> SlashResult:
    """/usage -- toggle show-usage.

    Also the handler for the /show alias: the HANDLERS table maps
    "/show" to this function (the same alias shape as /exit and /q
    under /quit), so the toggle logic has one body.
    """
    state.show_usage = not state.show_usage
    return SlashResult.ok([f"show-usage: {state.show_usage}"])


def _cmd_cost(state: ReplState, _rest: str) -> SlashResult:
    """/cost -- show accumulated token usage + cost."""
    resolved = require_client(state, "show cost")
    if isinstance(resolved, SlashResult):
        return resolved
    usage = resolved.usage
    cost_line = (
        f"${usage.cost_usd:.4f}"
        if usage.cost_usd is not None
        else "(no pricing for this model)"
    )
    lines = [
        f"usage: input={usage.input_tokens} "
        f"output={usage.output_tokens}  cost={cost_line}",
    ]
    if usage.by_model:
        for model, (in_t, out_t, cost) in sorted(usage.by_model.items()):
            model_cost = f"${cost:.4f}" if cost is not None else "-"
            lines.append(
                f"  {model}: in={in_t} out={out_t} cost={model_cost}"
            )
    return SlashResult.ok(lines)


def _cmd_cost_reset(state: ReplState, _rest: str) -> SlashResult:
    """/cost-reset -- clear the usage accumulator."""
    resolved = require_client(state, "reset usage")
    if isinstance(resolved, SlashResult):
        return resolved
    resolved.reset_usage()
    return SlashResult.ok(["usage reset"])


def _cmd_timing(state: ReplState, _rest: str) -> SlashResult:
    """/timing -- toggle show-timing."""
    state.show_timing = not state.show_timing
    return SlashResult.ok([f"show-timing: {state.show_timing}"])


def _cmd_temperature(state: ReplState, rest: str) -> SlashResult:
    """/temperature FLOAT (or 'off') -- set or clear the temperature override."""
    if rest.strip().lower() in ("off", "none", "default", ""):
        state.temperature = None
        return SlashResult.ok(["temperature: <unset> (model default)"])
    try:
        t = float(rest)
    except ValueError:
        return SlashResult.ok(
            ["Usage: /temperature FLOAT  (or 'off' to clear)"]
        )
    if not math.isfinite(t) or not (0.0 <= t <= 2.0):
        # NaN/inf (and out-of-range magnitudes) parse as floats but
        # ride the wire as non-standard JSON literals or invalid
        # requests; the boundary refuses at the command.
        return SlashResult.ok(
            ["temperature must be a finite value in [0.0, 2.0]"]
        )
    state.temperature = t
    return SlashResult.ok([f"temperature: {t}"])


def _cmd_max_tokens(state: ReplState, rest: str) -> SlashResult:
    """/max-tokens INT -- set the max_tokens override."""
    try:
        n = int(rest)
    except ValueError:
        return SlashResult.ok(["Usage: /max-tokens INT"])
    if n <= 0:
        # A zero or negative override is invalid caller input: it
        # would ride options to the provider as a bad request. The
        # boundary refuses at the slash command instead.
        return SlashResult.ok(["max-tokens must be a positive integer"])
    state.max_tokens = n
    return SlashResult.ok([f"max-tokens: {n}"])


def _cmd_stream(state: ReplState, rest: str) -> SlashResult:
    """/stream on|off -- toggle streaming mode (or no-arg to flip)."""
    val = rest.strip().lower()
    if val in ("on", "true", "1"):
        state.stream = True
    elif val in ("off", "false", "0"):
        state.stream = False
    elif val == "":
        state.stream = not state.stream
    else:
        return SlashResult.ok(
            ["Usage: /stream on|off  (or just /stream to toggle)"]
        )
    return SlashResult.ok([f"stream: {state.stream}"])