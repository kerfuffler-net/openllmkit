"""tools/bundle_check.py family-resolved price check (cost lives on the model
LINE; dated snapshots inherit it through the boundary-safe prefix; a line only
needs its own row when its price differs from what its family row would give it).
`check` must detect those exceptions itself.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools" / "bundle_check.py"


def _mod():
    spec = importlib.util.spec_from_file_location("bundle_check", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _p(i, o):
    return {"pricing": {"input_per_million": i, "output_per_million": o}}


MODELS = {"gpt-5": _p(1.25, 10.0), "gpt-5-mini": _p(0.25, 2.0), "no-price": {}}
BUNDLE = {"models": MODELS, "families": [{"prefix": "fam-x", **_p(2.0, 4.0)}]}


def _f(i, o):
    return {"input_cost_per_token": i / 1e6, "output_cost_per_token": o / 1e6}


def test_resolve_key_returns_the_longest_boundary_safe_match():
    m = _mod()
    assert m.resolve_key("gpt-5", BUNDLE)[:2] == ("exact", "gpt-5")
    assert m.resolve_key("gpt-5-mini-2025-08-07", BUNDLE)[:2] == ("family", "gpt-5-mini")
    assert m.resolve_key("gpt-5-2025-08-07", BUNDLE)[:2] == ("family", "gpt-5")
    assert m.resolve_key("gpt-50-future", BUNDLE)[:2] == ("none", None)


def test_resolve_key_ignores_models_prefix_and_case():
    m = _mod()
    assert m.resolve_key("models/GPT-5-x", BUNDLE)[:2] == ("family", "gpt-5")


def test_family_price_check_consistent_snapshots_need_no_row():
    m = _mod()
    r = m.family_price_check(
        ["gpt-5-2025-08-07", "gpt-5-mini-2025-08-07"], BUNDLE,
        {"gpt-5-2025-08-07": _f(1.25, 10.0), "gpt-5-mini-2025-08-07": _f(0.25, 2.0)})
    assert r["consistent"] == 2
    assert r["exceptions"] == []


def test_family_price_check_flags_a_line_priced_differently_from_its_family():
    m = _mod()
    r = m.family_price_check(
        ["gpt-5-pro-2025-10-06"], BUNDLE, {"gpt-5-pro-2025-10-06": _f(15.0, 120.0)})
    assert len(r["exceptions"]) == 1
    e = r["exceptions"][0]
    assert e["id"] == "gpt-5-pro-2025-10-06"
    assert e["resolves_to"] == "gpt-5"
    assert e["bundle"] == (1.25, 10.0)
    assert e["feed"] == (15.0, 120.0)
    assert r["consistent"] == 0


def test_family_price_check_skips_exact_and_unresolved_ids():
    m = _mod()
    r = m.family_price_check(
        ["gpt-5", "mystery-model"], BUNDLE,
        {"gpt-5": _f(9, 9), "mystery-model": _f(1, 1)})
    assert r == {"consistent": 0, "exceptions": [], "no_feed": [], "unpriced_family": []}


def test_family_price_check_reports_ids_without_feed_and_unpriced_family_rows():
    m = _mod()
    r = m.family_price_check(
        ["gpt-5-nofeed", "no-price-2026-01-01"], BUNDLE,
        {"no-price-2026-01-01": _f(1, 1)})
    assert r["no_feed"] == ["gpt-5-nofeed"]
    assert r["unpriced_family"] == ["no-price-2026-01-01"]


def test_family_price_check_tolerates_float_noise():
    m = _mod()
    models = {"m": _p(0.3, 2.5)}
    r = m.family_price_check(["m-2026-01-01"], {"models": models},
                             {"m-2026-01-01": {"input_cost_per_token": 3e-07,
                                               "output_cost_per_token": 2.5e-06}})
    assert r["exceptions"] == [] and r["consistent"] == 1


def test_report_renders_the_family_section():
    m = _mod()
    out = m.render_report("openai", {"family": {
        "consistent": 40,
        "exceptions": [{"id": "gpt-5-pro-x", "resolves_to": "gpt-5",
                        "bundle": (1.25, 10.0), "feed": (15.0, 120.0)}],
        "no_feed": ["a"], "unpriced_family": ["b"]}})
    assert "family" in out.lower()
    assert "gpt-5-pro-x" in out and "gpt-5" in out
    assert "40" in out
