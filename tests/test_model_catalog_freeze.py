"""The catalog era freeze: MappingProxyType payloads at commit.

The H23 cure: the cached era's dict payloads are read-only
process-wide -- a would-be in-place writer gets TypeError instead
of silently editing an era another consumer is reading. Rows hand
out only through the accessor-level private copies.
"""

from __future__ import annotations

import json
from types import MappingProxyType

import pytest

from llmkit.model_catalog import _Loaded
from llmkit.model_info import SCHEMA_VERSION, ModelInfoLookup


_REASONING = {
    "profiles": {
        "p1": {
            "off": {"native": {}, "exact": False},
            "on": {"native": {}, "exact": False},
            "max": {"native": {}, "exact": False},
        }
    }
}


def _patch(monkeypatch, data):
    payload = {
        "schema_version": SCHEMA_VERSION,
        "provider": "openai",
        "models": data,
        "defaults": {"completion": False},
        "reasoning": _REASONING,
    }
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": json.dumps(payload),
    )


def _rows():
    return {
        "gpt-x": {
            "capabilities": {"completion": True}, "context_window": 8192,
        },
        "gpt-y": {
            "capabilities": {"completion": True}, "context_window": 16384,
        },
    }


@pytest.fixture()
def lookup(monkeypatch):
    _patch(monkeypatch, _rows())
    return ModelInfoLookup("openai")


def test_era_payloads_are_read_only(lookup):
    snap = lookup._ensure_loaded()
    assert isinstance(snap.cache, MappingProxyType)
    assert isinstance(snap.defaults, MappingProxyType)
    assert snap.reasoning is not None
    assert isinstance(snap.reasoning, MappingProxyType)
    with pytest.raises(TypeError):
        snap.cache["gpt-z"] = _rows()
    with pytest.raises(TypeError):
        snap.defaults["completion"] = True
    with pytest.raises(TypeError):
        snap.reasoning["profiles"] = {}


def test_rows_are_private_copies_independent_per_consumer(lookup):
    a = lookup.lookup("gpt-x")
    b = lookup.lookup("gpt-x")
    assert a is not b
    # A caller-side mutation must not leak into another consumer's
    # row (the H23 isolation law) nor into the cached era itself.
    a.source = "caller-ghost"
    assert b.source != "caller-ghost"
    a.raw["capabilities"] = {}
    assert b.raw.get("capabilities") == {"completion": True}
    snap = lookup._ensure_loaded()
    assert snap.cache["gpt-x"].raw.get("capabilities") == {
        "completion": True}


def test_default_era_arms_stay_read_only():
    era = _Loaded()
    assert isinstance(era.cache, MappingProxyType)
    assert isinstance(era.defaults, MappingProxyType)
    assert era.reasoning is None


def test_reasoning_block_hands_out_a_plain_deep_copy(lookup):
    blk = lookup.reasoning_block()
    assert type(blk) is dict
    assert blk == _REASONING
    era_native = lookup._ensure_loaded().reasoning
    assert blk is not era_native
    blk["profiles"]["p1"]["off"]["native"]["injected"] = True
    fresh = lookup.reasoning_block()
    assert "injected" not in fresh["profiles"]["p1"]["off"]["native"]
    assert "injected" not in era_native["profiles"]["p1"]["off"]["native"]
