"""Cost accounting: a pure function over one resolved ModelPricing.

Costs are in **dollars per million tokens** (the unit most providers
use on their pricing pages). The cost of a single call: the uncached
input remainder at the input rate, the cached-read and cache-write
buckets at their rates, and output at the output rate -- all per
million tokens (tier cliffs, effective-date steps, and subset cache
math; see :func:`compute_cost`).

Pricing is an ordinary field of the model ladder (spec 050): the
client resolves ``ModelInfo.pricing`` and hands it here. This module
holds no table, no lookup and no id matching.
"""

from __future__ import annotations

import datetime
import math
from typing import Any

from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError
from llmkit.model_info_parse import (  # noqa: F401  (re-exported; these import paths are pinned by tests)
    ModelPricing,
    PricingStep,
    PricingTier,
)

# The module's unit: prices are USD per million tokens.
PER_MILLION: float = 1_000_000.0

# Pricing table value: the table carries ModelPricing
# objects -- ONE representation; the schema v3 classes carry tiers
# and rate_steps a tuple cannot. Legacy hand-written tuple overrides
# (2- and 3-tuples) are tolerated AT THE BOUNDARY: _coerce_pricing
# converts them once, in the client, so the caller table never holds
# two shapes downstream and no consumer ever sees a tuple.
PricingValue = (
    ModelPricing
    | tuple[float, float]
    | tuple[float, float, float | None]
)


def coerce_pricing(model_id: str, value: PricingValue) -> ModelPricing:
    """Normalize a caller-table entry to :class:`ModelPricing`.

    Legacy hand-written tuple overrides convert HERE -- at the
    boundary, once -- so the table holds one shape. Anything else is
    a data error and fails loud (never a silent flat-rate guess).
    """
    if isinstance(value, ModelPricing):
        # Already the canonical typed shape -- but a hand-constructed
        # or stale-cached instance carries no parser gate: the same
        # shape gates the tuple arm's rows ride (one home; the same
        # conditions, this door's error class and face).
        _pricing_shape_gates(
            value, prefix=f"{model_id!r} pricing",
            exc=LLMKitConfigurationError,
        )
        return value

    def _numeric_rate(rate: Any) -> bool:
        return isinstance(rate, (int, float)) and not isinstance(rate, bool)

    def _nonnegative_rate(rate: Any) -> bool:
        # Non-finite rates refuse separately: inf passes >= 0 but
        # breaks downstream arithmetic.
        return _numeric_rate(rate) and rate >= 0 and math.isfinite(rate)

    if isinstance(value, tuple) and len(value) == 2:
        if not (_nonnegative_rate(value[0]) and _nonnegative_rate(value[1])):
            raise LLMKitConfigurationError(
                f"pricing entry for {model_id!r} carries non-numeric, "
                f"negative, or non-finite rates {value!r}; expected "
                "nonnegative finite numbers per million tokens"
            )
        built = ModelPricing(
            input_per_million=value[0], output_per_million=value[1]
        )
        # The SAME shape gates every row rides (one home): the fast
        # tuple face above names the caller's own shape; the shared
        # gate catches whatever a future gate edit adds.
        _pricing_shape_gates(
            built, prefix=f"{model_id!r} pricing",
            exc=LLMKitConfigurationError,
        )
        return built
    if isinstance(value, tuple) and len(value) == 3:
        if not (_nonnegative_rate(value[0]) and _nonnegative_rate(value[1])):
            raise LLMKitConfigurationError(
                f"pricing entry for {model_id!r} carries non-numeric, "
                f"negative, or non-finite rates {value!r}; expected "
                "nonnegative finite numbers per million tokens"
            )
        if value[2] is not None and not _nonnegative_rate(value[2]):
            raise LLMKitConfigurationError(
                f"pricing entry for {model_id!r} carries a non-numeric, "
                f"negative, or non-finite cached rate {value[2]!r}; "
                "expected a nonnegative finite number or None"
            )
        built = ModelPricing(
            input_per_million=value[0],
            output_per_million=value[1],
            cached_input_per_million=value[2],
        )
        # The SAME shape gates every row rides (one home).
        _pricing_shape_gates(
            built, prefix=f"{model_id!r} pricing",
            exc=LLMKitConfigurationError,
        )
        return built
    raise LLMKitConfigurationError(
        f"pricing entry for {model_id!r} is {type(value).__name__}; "
        "expected ModelPricing or a (input, output[, cached]) tuple"
    )


def _pricing_shape_gates(
    prices: "ModelPricing",
    *,
    prefix: str,
    exc: "type[Exception]",
) -> None:
    """The pricing-row shape gates, ONE home for both doors (the
    coercion door and the compute door): rates must be finite,
    non-negative numbers (bool is a flag, never a rate; None rides
    as the absent face), tiers require absolute input/output rates
    with a positive non-boolean threshold, steps ride strict ISO
    dates, and tiers/rate_steps/step-tiers ascend strictly (the
    selection laws take the LAST matching entry; an unordered row
    would silently invert the rates). Each door wraps the same
    conditions in its own error class: ``exc`` carries the raise
    and ``prefix`` carries the door's message face."""

    def _rate(owner: str, rate: Any) -> None:
        if rate is None:
            return
        if (isinstance(rate, bool)
                or not isinstance(rate, (int, float))
                or not math.isfinite(rate) or rate < 0):
            raise exc(
                f"{prefix} rate must be a finite "
                f"non-negative number, got {owner}={rate!r}")

    def _tier(owner: str, tier: Any) -> None:
        # A tier is absolute-rate (self-contained): both base rates
        # REQUIRED, the cache buckets may ride as None.
        if tier.input_per_million is None or tier.output_per_million is None:
            raise exc(
                f"{prefix} {owner} requires "
                f"absolute input and output rates")
        for _name in ("input_per_million", "output_per_million",
                      "cached_input_per_million",
                      "cache_write_per_million"):
            _rate(owner, getattr(tier, _name))
        _over = tier.over_prompt_tokens
        if isinstance(_over, bool) or not isinstance(_over, int) \
                or _over <= 0:
            raise exc(
                f"{prefix} {owner} over_prompt_tokens must be a "
                f"positive non-boolean int, got {_over!r}")

    for _rate_v in (prices.input_per_million, prices.output_per_million,
                    prices.cached_input_per_million,
                    prices.cache_write_per_million):
        _rate("base", _rate_v)
    for _tier_v in prices.tiers or ():
        _tier(f"tier {_tier_v.over_prompt_tokens!r}", _tier_v)
    for _step in prices.rate_steps or ():
        try:
            datetime.date.fromisoformat(_step.effective_from)
        except (TypeError, ValueError):
            raise exc(
                f"{prefix} step effective_from must be a strict "
                f"YYYY-MM-DD date, got {_step.effective_from!r}")
        for _name in ("input_per_million", "output_per_million",
                      "cached_input_per_million",
                      "cache_write_per_million"):
            _rate(f"step {_step.effective_from!r}",
                  getattr(_step, _name))
        for _sub in _step.tiers or ():
            _tier(
                f"step {_step.effective_from!r} tier "
                f"{_sub.over_prompt_tokens!r}", _sub)
        _subs = tuple(_step.tiers or ())
        for _prev, _next in zip(_subs, _subs[1:]):
            if not _next.over_prompt_tokens > _prev.over_prompt_tokens:
                raise exc(
                    f"{prefix} step {_step.effective_from!r} tiers must "
                    f"ascend strictly by over_prompt_tokens, got "
                    f"{[t.over_prompt_tokens for t in _subs]!r}")
    # The selection laws in compute_cost take the LAST matching
    # entry (the last tier the prompt package exceeds, the last
    # step whose date has arrived): an unordered caller table
    # would silently invert the rates. Strict ascent (the
    # duplicate face included) matches the bundled parser's gate;
    # dates compare as parsed dates, never as strings.
    _tiers = list(prices.tiers or ())
    for _prev, _next in zip(_tiers, _tiers[1:]):
        if not _next.over_prompt_tokens > _prev.over_prompt_tokens:
            raise exc(
                f"{prefix} tiers must ascend strictly by "
                f"over_prompt_tokens, got "
                f"{[t.over_prompt_tokens for t in _tiers]!r}")
    _dates = [datetime.date.fromisoformat(s.effective_from)
              for s in prices.rate_steps or ()]
    for _pd, _nd in zip(_dates, _dates[1:]):
        if not _nd > _pd:
            raise exc(
                f"{prefix} rate_steps must ascend strictly "
                f"by effective_from, got "
                f"{[s.effective_from for s in prices.rate_steps or ()]!r}")


def compute_cost(
    prices: ModelPricing | None,
    usage: dict[str, Any] | None,
    *,
    now: datetime.date | datetime.datetime | None = None,
) -> float | None:
    """Compute the cost of a single call in USD. Returns None when
    there is no complete pricing or no usage is reported.

    - CLIFF SELECTION: the last ``tiers`` entry whose
      ``over_prompt_tokens`` the request's prompt package EXCEEDS
      re-prices the ENTIRE request (all three providers bill
      per-request). The basis is the canonical ``input_tokens`` --
      the full prompt package including cache reads and writes.
    - PREREQUISITES: tiers must ascend strictly by
      ``over_prompt_tokens`` and rate_steps by ``effective_from`` --
      the same gate coerce_pricing applies to table rows, applied
      here so a hand-constructed row cannot invert the selection
      laws by arriving unsorted (a malformed row raises
      :class:`LLMKitRequestError`; a row without both base rates
      still returns ``None``).
    - STEP SELECTION: the last ``rate_steps`` entry with
      ``effective_from <= now`` (default: today) provides the
      effective rate set; ``None`` members inherit the base block
      (a step is a patch); the step's own ``tiers`` apply for its
      period, else the base's.
    - SUBSET CACHE MATH: ``cached_input_tokens`` and
      ``cache_creation_input_tokens`` are SUBSETS of the canonical
      ``input_tokens`` package. Each bucket bills at its own rate
      (``None`` falls back to the input rate), the remainder at the
      input rate. The invariant is enforced at bill time: the
      buckets clamp to the package (reads first, then writes), so
      the billed input-side total always equals the package --
      honest usage bills exactly as declared, and an absent or zero
      package means no bucket bills at all.
    """
    if not usage or prices is None:
        return None
    if not prices.complete:
        # An entry without both base rates cannot bill; the honest
        # answer is None (unpriced_calls counts it upstream).
        return None
    # The token counts feed arithmetic and pricing math directly:
    # a malformed usage shape (a string or negative token count)
    # must refuse typed, never ride the sums -- the usage-shape
    # family is the request family (the same-law boundary the
    # TokenUsage and record_usage gates enforce).
    for _key in ("input_tokens", "output_tokens", "cached_input_tokens",
                 "cache_creation_input_tokens"):
        _count = usage.get(_key)
        if _count is not None and (
                isinstance(_count, bool)
                or not isinstance(_count, int) or _count < 0):
            raise LLMKitRequestError(
                f"usage {_key} must be a non-negative integer, "
                f"got {_count!r}")
    # compute_cost is public: hand-constructed or deserialized
    # ModelPricing objects arrive without coerce_pricing's gate. The
    # SAME shape gates ride both doors (one home), each wrapped in
    # its own error class and face. A missing rate on the model row
    # stays the documented inherit face (None inherits upstream); a
    # tier's rates ride the same absolute requirement the parser
    # enforces.
    _pricing_shape_gates(prices, prefix="pricing", exc=LLMKitRequestError)
    # Effective rate set: the last step whose date has arrived
    # (steps ascend, parse-validated; None members inherit the base
    # -- a step is a patch). The step's own tiers arm for its
    # period, else the base's (conservative: a cliff never
    # silently disarms on a date change).
    eff: ModelPricing | PricingTier = prices
    tiers = prices.tiers
    if prices.rate_steps:
        if now is None:
            today = datetime.date.today()
        elif isinstance(now, datetime.datetime):
            # datetime.datetime IS a datetime.date subclass (callers
            # pass one): normalize via .date() or the tier comparison
            # raises TypeError (date vs datetime never compare; the
            # type checker sees only the declared date).
            today = now.date()
        else:
            today = now
        for step in prices.rate_steps:
            if datetime.date.fromisoformat(step.effective_from) <= today:
                eff = ModelPricing(
                    input_per_million=(
                        step.input_per_million
                        if step.input_per_million is not None
                        else prices.input_per_million
                    ),
                    output_per_million=(
                        step.output_per_million
                        if step.output_per_million is not None
                        else prices.output_per_million
                    ),
                    cached_input_per_million=(
                        step.cached_input_per_million
                        if step.cached_input_per_million is not None
                        else prices.cached_input_per_million
                    ),
                    cache_write_per_million=(
                        step.cache_write_per_million
                        if step.cache_write_per_million is not None
                        else prices.cache_write_per_million
                    ),
                )
                tiers = step.tiers if step.tiers is not None else prices.tiers

    # Cliff: the last tier whose threshold the prompt package exceeds
    # re-prices the whole request (per-request, never pro-rated).
    prompt_package = usage.get("input_tokens") or 0
    if tiers:
        for tier in tiers:
            if prompt_package > tier.over_prompt_tokens:
                eff = tier

    in_rate = eff.input_per_million
    out_rate = eff.output_per_million
    cached_rate = eff.cached_input_per_million
    if cached_rate is None:
        cached_rate = in_rate
    write_rate = eff.cache_write_per_million
    if write_rate is None:
        write_rate = in_rate

    in_t = usage.get("input_tokens") or 0
    out_t = usage.get("output_tokens") or 0
    cached_t = usage.get("cached_input_tokens") or 0
    write_t = usage.get("cache_creation_input_tokens") or 0
    # The cached-read and cache-write buckets are SUBSETS of the
    # canonical ``input_tokens`` package (the Anthropic fold makes it
    # the full prompt): each bills at its own rate, the remainder at
    # the input rate. The subset invariant is enforced at bill time:
    # the buckets clamp to the package (cache-read first, then
    # cache-write), so an over-reported bucket can never bill beyond
    # the input total -- honest usage rides exactly as declared.
    # output_tokens is the billed output total for every provider
    # (reasoning included) -- billed once, at the output rate.
    cached_billed = min(cached_t, max(in_t, 0))
    write_billed = min(write_t, max(in_t - cached_billed, 0))
    uncached = max(in_t - cached_billed - write_billed, 0)
    return (
        uncached * (in_rate or 0.0)
        + out_t * (out_rate or 0.0)
        + cached_billed * (cached_rate or 0.0)
        + write_billed * (write_rate or 0.0)
    ) / PER_MILLION


# Public surface. The pricing types re-export from the
# parser's one home (model_info_parse); __all__ marks the
# re-exports used.
__all__ = [
    "compute_cost",
    "coerce_pricing",
    "ModelPricing",
    "PER_MILLION",
    "PricingStep",
    "PricingTier",
    "PricingValue",
]
