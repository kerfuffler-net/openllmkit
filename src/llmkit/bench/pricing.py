"""The bench pricing memo.

One home for the shared per-run pricing resolve: the per-call cost
faces, the aggregation rates memo, and the rollups ride one
resolve-model-info call per unique model id across the run.
"""

from __future__ import annotations

import threading
from typing import Any


# The shared pricing memo's write lock: the check-then-write in
# _pricing_of races in --parallel mode; setdefault under this lock
# keeps the memo's dict consistent (the fetch itself stays outside
# -- holding a lock across network calls would serialize workers).
_PRICES_LOCK = threading.Lock()


def _bare_model(model: str) -> str:
    """Strip the provider prefix: 'mock/helmsman' -> 'helmsman'.

    The id compute_cost prices; bare ids pass through unchanged
    (split's [-1] on a prefixless string is the string itself).
    """
    return model.split("/", 1)[-1]


def _pricing_of(client: Any, model: str, prices: dict[str, Any] | None = None) -> Any:
    """The resolved row's pricing for ``model`` (the ladder's ordinary
    pricing field, via the client); None when the model has no row.

    ``prices`` is a bench-level memo: one resolved pricing per full
    model id across the whole run (the per-call and per-aggregation
    repeat lookups ride it), threaded through from ``run_bench``.
    """
    if client is None:
        return None
    if prices is not None and model in prices:
        return prices[model]
    info = client.resolve_model_info(
        _bare_model(model),
        model.split("/", 1)[0] if "/" in model else None,
    )
    pricing = None if info is None else info.pricing
    if prices is not None:
        # Memo writes ride the module lock. setdefault makes each
        # write win-or-lose-atomic: the first resolve for a model
        # sets the value; later resolves never clobber it. Racing
        # workers may still resolve the same model redundantly, but
        # the memo itself stays consistent.
        with _PRICES_LOCK:
            prices.setdefault(model, pricing)
    return pricing
