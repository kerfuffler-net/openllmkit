"""Consumer capability rows join the one ladder (compose, spec 050)."""

from __future__ import annotations

import json

from llmkit.model_info import SCHEMA_VERSION, ModelInfo, get_lookup
from llmkit.model_resolve import ConsumerModelData, compose

_UNKNOWN = "zzz-m30-unknown-model"


def _consumer(tmp_path, **extra):
    payload = {"schema_version": SCHEMA_VERSION, "provider": "openai", "models": {}}
    payload.update(extra)
    p = tmp_path / "c.json"
    p.write_text(json.dumps(payload))
    return ConsumerModelData("openai", str(p))


def test_consumer_family_row_fills_gap_for_unknown_id(tmp_path):
    assert compose("openai", _UNKNOWN) is None
    c = _consumer(tmp_path, families=[{"prefix": "zzz-m30", "capabilities": {"vision": True}}])
    assert compose("openai", _UNKNOWN, consumer=c).capabilities["vision"] is True


def test_bundled_answer_beats_consumer(tmp_path):
    lk = get_lookup("openai")
    mid = next(
        m.id for m in lk.iter_models()
        if (m.raw or {}).get("capabilities") is not None
    )
    base = compose("openai", mid)
    flipped = not base.capabilities.get("vision", False)
    c = _consumer(tmp_path, families=[{"prefix": mid, "capabilities": {"vision": flipped}}])
    assert compose("openai", mid, consumer=c).capabilities == base.capabilities


def test_live_api_caps_overlay_consumer(tmp_path):
    c = _consumer(tmp_path, families=[{"prefix": "zzz-m30", "capabilities": {"vision": True}}])
    live = ModelInfo(id=_UNKNOWN, provider="openai",
                     api_caps={"vision": False}, api_caps_exhaustive=False)
    got = compose("openai", _UNKNOWN, live, consumer=c)
    assert got.capabilities["vision"] is False


def test_consumer_family_skips_exact_keys(tmp_path):
    # Exact keys never claim family (the shared matcher law): a
    # families row whose id exactly equals the model id answers at
    # the exact rung, not as a loose family match.
    c = _consumer(tmp_path, families=[{"prefix": _UNKNOWN, "capabilities": {"vision": True}}])
    assert c.family(_UNKNOWN) is None
