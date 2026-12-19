"""The usage/pricing seam: the cost resolution and the record_usage
shape gate (the lock discipline stays with the IO mixins in base)."""

from __future__ import annotations

import threading
from typing import Any, TYPE_CHECKING

from llmkit import pricing as _pricing
from llmkit.model_info import longest_prefix_match
from llmkit.errors import LLMKitRequestError

if TYPE_CHECKING:
    from llmkit.model_info import ModelInfo, ModelPricing
    from llmkit.model_resolve import ConsumerModelData


class UsageMixin:
    """The pricing + recorded-cost seam."""

    _pricing: "dict[str, Any] | None"
    _lock: threading.Lock
    _resolved_model_info: "dict[tuple[str, str], ModelInfo | None]"
    _default_provider: "str | None"
    _consumer_data: "dict[str, ConsumerModelData]"
    cost_tracking: bool

    def _pricing_for(
        self, model_name: str, provider_key: str | None,
    ) -> "ModelPricing | None":
        """The pricing the cost reads: the caller's ``ClientConfig.pricing``
        table is the explicit top rung (exact, then longest prefix);
        otherwise the resolved row's ``pricing`` (the ladder's ordinary
        field). Never touches the network: a row not yet cached is
        composed from local data only."""
        table = self._pricing
        if table:
            if model_name in table:
                return _pricing.coerce_pricing(model_name, table[model_name])
            hit = longest_prefix_match(model_name, (table,))
            if hit is not None:
                return _pricing.coerce_pricing(model_name, hit[1])
        prov_key = provider_key or self._default_provider
        if prov_key is None:
            return None
        with self._lock:
            row = self._resolved_model_info.get((prov_key, model_name))
        if row is None:
            from llmkit.model_resolve import compose as _compose
            row = _compose(prov_key, model_name, None,
                           consumer=self._consumer_data.get(prov_key))
        return None if row is None else row.pricing

    def _resolve_recorded_cost(
        self, model_name: str, usage: dict[str, Any] | None,
        cost: float | None, provider_key: str | None = None,
    ) -> float | None:
        """The pre-lock half of record_usage, shared by the sync
        and async twins: price the call from the resolved row (or the
        caller's table) when no cost is given; ``cost_tracking=False``
        forces None. The lock discipline stays per-twin; only this
        no-lock half is shared."""
        if cost is None and self.cost_tracking:
            return _pricing.compute_cost(
                self._pricing_for(model_name, provider_key), usage)
        if not self.cost_tracking:
            return None
        return cost


def _validate_usage_shape(model_name: str, usage: dict[str, Any]) -> None:
    """Verify a hand-fed usage dict is integer counts (the record_usage
    contract): a non-mapping, or a mapping with a non-integer value,
    raises a typed request error naming the offending key --
    TokenUsage.accumulated refuses the same values, so the gate and
    the accumulator fail on the same call face instead of at
    different layers. ``None`` rides (that key is simply uncounted)."""
    if not isinstance(usage, dict):
        raise LLMKitRequestError(
            f"record_usage({model_name!r}): usage must be a dict of "
            f"integer token counts; got {type(usage).__name__}"
        )
    for k, v in usage.items():
        # bool subclasses int, so the numeric face alone would count
        # ``True`` as a token: it is refused before that face reads.
        # A float (including NaN/inf) rides the type arm: token
        # counts are integers, and accumulated() reads the same law
        # -- one rule set, both layers. Negative counts are never
        # honest usage and refuse typed here.
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int):
            raise LLMKitRequestError(
                f"record_usage({model_name!r}): usage[{k!r}] must be an "
                f"integer token count or None (bool excluded); got "
                f"{type(v).__name__} ({v!r})"
            )
        if v < 0:
            raise LLMKitRequestError(
                f"record_usage({model_name!r}): usage[{k!r}] must be "
                f"non-negative; got {v!r}"
            )
