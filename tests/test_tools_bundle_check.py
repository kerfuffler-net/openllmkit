"""tools/bundle_check.py -- the pure diff logic of the bundle maintenance `check` mode.

Plan: plans/2026-10-16_bundle_maintenance_tooling.md. The tool REPORTS; it never edits
bundle files. These pins cover the network-free core (id diff, price diff, shutdown feed,
staleness, resolution class).
"""
from __future__ import annotations

import datetime
import importlib.util
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools" / "bundle_check.py"


def _mod():
    spec = importlib.util.spec_from_file_location("bundle_check", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


TODAY = datetime.date(2026, 10, 16)


def test_id_diff_new_and_gone():
    m = _mod()
    r = m.diff_ids({"a", "b", "c"}, {"b", "c", "d"})
    assert r["new_live"] == ["d"]
    assert r["gone"] == ["a"]


def test_id_diff_ignores_models_prefix_and_case():
    m = _mod()
    r = m.diff_ids({"gemini-2.5-flash"}, {"models/gemini-2.5-flash"})
    assert r == {"new_live": [], "gone": []}


def test_resolution_class_exact_family_none():
    m = _mod()
    models = {"models": {"gpt-5": {}, "gpt-5.5": {}}, "families": [{"prefix": "o3"}]}
    assert m.resolution_class("gpt-5.5", models) == "exact"
    assert m.resolution_class("gpt-5.5-2026-01-01", models) == "family"
    assert m.resolution_class("gpt-50-future", models) == "none"      # boundary-safe
    assert m.resolution_class("claude-x", models) == "none"
    assert m.resolution_class("o3-pro-2025-06-10", models) == "family"      # families list answers too


def test_price_diff_flags_disagreement_and_missing_feed_rows():
    m = _mod()
    bundle = {
        "m-same": {"pricing": {"input_per_million": 1.0, "output_per_million": 2.0}},
        "m-diff": {"pricing": {"input_per_million": 1.0, "output_per_million": 2.0}},
        "m-none": {"pricing": {"input_per_million": 1.0, "output_per_million": 2.0}},
        "m-unpriced": {},
    }
    feed = {
        "m-same": {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
        "m-diff": {"input_cost_per_token": 1e-6, "output_cost_per_token": 3e-6},
    }
    r = m.diff_prices(bundle, feed)
    assert [d["id"] for d in r["disagree"]] == ["m-diff"]
    assert r["disagree"][0]["bundle"] == (1.0, 2.0)
    assert r["disagree"][0]["feed"] == (1.0, 3.0)
    assert r["not_in_feed"] == ["m-none"]
    assert r["agree"] == 1


def test_price_diff_tolerates_float_noise():
    m = _mod()
    bundle = {"m": {"pricing": {"input_per_million": 0.3, "output_per_million": 2.5}}}
    feed = {"m": {"input_cost_per_token": 3e-07, "output_cost_per_token": 2.5e-06}}
    assert m.diff_prices(bundle, feed)["disagree"] == []


def test_shutdown_report_only_bundled_ids_past_and_soon():
    m = _mod()
    live = [
        {"id": "old", "shutdown_date": "2026-09-28"},      # past
        {"id": "soon", "shutdown_date": "2026-10-23"},     # within 30d
        {"id": "far", "shutdown_date": "2027-06-01"},      # beyond window
        {"id": "unbundled", "shutdown_date": "2026-09-01"},
        {"id": "none-set"},
    ]
    r = m.shutdown_report(live, {"old", "soon", "far", "none-set"}, TODAY, within_days=30)
    assert [x["id"] for x in r["past"]] == ["old"]
    assert [x["id"] for x in r["soon"]] == ["soon"]
    assert r["soon"][0]["days"] == 7


def test_staleness_reports_missing_and_old_rows():
    m = _mod()
    models = {
        "fresh": {"verified_at": "2026-10-10"},
        "old": {"verified_at": "2026-06-01"},
        "never": {},
        "price-old": {"verified_at": "2026-10-10",
                      "pricing": {"input_per_million": 1, "verified_at": "2026-05-01"}},
    }
    r = m.staleness(models, TODAY, max_age_days=90)
    assert r["never_verified"] == ["never"]
    assert [x["id"] for x in r["stale"]] == ["old"]
    assert [x["id"] for x in r["stale_price"]] == ["price-old"]


def test_render_report_is_text_with_section_headers():
    m = _mod()
    out = m.render_report("openai", {
        "ids": {"new_live": ["x"], "gone": ["y"]},
        "prices": {"disagree": [], "not_in_feed": [], "agree": 3},
        "shutdown": {"past": [], "soon": []},
        "stale": {"never_verified": [], "stale": [], "stale_price": []},
        "resolution": {"x": "none"},
    })
    assert "openai" in out and "new_live" in out.replace(" ", "_") or "new" in out.lower()
    assert "x" in out and "y" in out
