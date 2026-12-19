"""Row provenance: optional per-model `verified_at` (ISO date)
and `source` (str), and `verified_at` inside the pricing block, so the maintenance tool can
report staleness per row. Additive: schema_version stays 2 so existing consumer JSON loads.
Strict allowlist still rejects typos; wrong types and non-ISO dates fail the load."""
from __future__ import annotations

import json

import pytest

from llmkit.errors import LLMKitConfigurationError
from llmkit.model_info import ModelInfoLookup
from llmkit.model_info_parse import SCHEMA_VERSION


def _load(monkeypatch, models: dict) -> ModelInfoLookup:
    data = {"schema_version": SCHEMA_VERSION, "provider": "openai", "defaults": {}, "models": models}
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": json.dumps(data),
    )
    lk = ModelInfoLookup("openai")
    lk._ensure_loaded()
    return lk


def test_row_verified_at_and_source_load(monkeypatch):
    lk = _load(monkeypatch, {"gpt-x": {
        "context_window": 1000, "verified_at": "2026-10-16",
        "source": "https://example.test/pricing"}})
    assert lk.load_succeeded() is True
    assert lk.lookup("gpt-x").context_window == 1000


def test_pricing_verified_at_loads_and_price_survives(monkeypatch):
    lk = _load(monkeypatch, {"gpt-x": {"pricing": {
        "input_per_million": 1.0, "output_per_million": 2.0, "verified_at": "2026-10-16"}}})
    assert lk.load_succeeded() is True
    p = lk.lookup("gpt-x").pricing
    assert (p.input_per_million, p.output_per_million) == (1.0, 2.0)


def test_typo_of_the_new_keys_still_rejected(monkeypatch):
    # Strict-key violations fail the load LOUD.
    with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
        _load(monkeypatch, {"gpt-x": {"verifed_at": "2026-10-16"}})
    with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
        _load(monkeypatch, {"gpt-x": {"sorce": "x"}})


def test_non_iso_or_non_string_verified_at_rejected(monkeypatch):
    for bad in ("16/10/2026", "yesterday", 20261016, None, True):
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            _load(monkeypatch, {"gpt-x": {"verified_at": bad}})
    with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
        _load(monkeypatch, {"gpt-x": {"pricing": {"input_per_million": 1, "verified_at": "soon"}}})


def test_non_string_source_rejected(monkeypatch):
    for bad in (5, ["a"], {"a": 1}, True):
        with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
            _load(monkeypatch, {"gpt-x": {"source": bad}})
