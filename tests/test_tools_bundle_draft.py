"""tools/bundle_check.py `draft` mode (plan 2026-10-16_bundle_maintenance_tooling.md).

draft proposes rows for live-but-unbundled ids. It NEVER edits bundle files: it writes a
patch file. Every drafted row must pass the strict loader (_parse_model_entry) before it is
written. Human-only facts (tier, default_max_tokens) are left out and named in _note;
nothing is marked verified.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from llmkit.model_read import _parse_model_entry

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "bundle_check.py"


def _mod():
    spec = importlib.util.spec_from_file_location("bundle_check", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_gemini_row_takes_context_window_from_live_entry():
    m = _mod()
    row = m.draft_row("gemini", "gemini-x", {"id": "gemini-x", "inputTokenLimit": 1048576}, None)
    assert row["context_window"] == 1048576
    _parse_model_entry("gemini", "gemini-x", row)


def test_feed_price_becomes_a_pricing_block_marked_unverified():
    m = _mod()
    feed = {"input_cost_per_token": 3e-07, "output_cost_per_token": 2.5e-06,
            "cache_read_input_token_cost": 3e-08}
    row = m.draft_row("openai", "gpt-x", {"id": "gpt-x"}, feed)
    p = row["pricing"]
    assert round(p["input_per_million"], 6) == 0.3
    assert round(p["output_per_million"], 6) == 2.5
    assert round(p["cached_input_per_million"], 6) == 0.03
    assert "verified_at" not in p and "verified_at" not in row
    assert "DRAFT" in row["_note"] and "pricing" in row["_note"]
    _parse_model_entry("openai", "gpt-x", row)


def test_human_only_fields_are_never_invented():
    m = _mod()
    row = m.draft_row("openai", "gpt-x", {"id": "gpt-x"}, None)
    assert "tier" not in row and "default_max_tokens" not in row and "pricing" not in row
    assert "TODO" in row["_note"]
    _parse_model_entry("openai", "gpt-x", row)


def test_source_records_where_the_facts_came_from():
    m = _mod()
    row = m.draft_row("openai", "gpt-x", {"id": "gpt-x"}, {"input_cost_per_token": 1e-6,
                                                          "output_cost_per_token": 2e-6})
    assert "litellm" in row["source"].lower()


def test_build_draft_covers_only_new_live_ids_and_validates(tmp_path):
    m = _mod()
    live = [{"id": "a"}, {"id": "b"}, {"id": "gone-no"}]
    draft = m.build_draft("openai", ["a", "b"], live, {"a": {"input_cost_per_token": 1e-6,
                                                              "output_cost_per_token": 2e-6}},
                          {"models": {}, "families": []})
    assert sorted(draft["models"]) == ["a", "b"]
    assert draft["schema_version"] == 4
    assert draft["provider"] == "openai"
    assert "gone-no" not in draft["models"]


def test_write_draft_writes_a_file_and_leaves_the_bundle_alone(tmp_path):
    m = _mod()
    bundle = ROOT / "src" / "llmkit" / "data" / "openai_models.json"
    before = bundle.read_bytes()
    out = m.write_draft(tmp_path, "openai", {"provider": "openai", "models": {"a": {"_note": "DRAFT"}}},
                        today="2026-10-16")
    assert out.parent == tmp_path and out.exists()
    assert json.loads(out.read_text())["models"]["a"]["_note"] == "DRAFT"
    assert bundle.read_bytes() == before


def test_invalid_row_is_refused_not_written(tmp_path):
    m = _mod()
    import pytest
    with pytest.raises(ValueError):
        m.write_draft(tmp_path, "openai", {"provider": "openai", "models": {"a": {"typo_key": 1}}},
                      today="2026-10-16")
    assert list(tmp_path.iterdir()) == []


def test_draft_is_stamped_with_the_loader_schema_and_inherits_the_resolving_profile():
    m = _mod()
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from llmkit.model_info_parse import SCHEMA_VERSION
    bundle = {"models": {"fam-a": {"reasoning_profile": "prof-a"}}, "families": [{"prefix": "fam-b", "reasoning_profile": "prof-b"}]}
    ids = ["fam-a-2099-01-01", "fam-b-2099-01-01", "unrelated-x"]
    draft = m.build_draft("openai", ids, [{"id": i} for i in ids], {}, bundle)
    assert draft["schema_version"] == SCHEMA_VERSION
    assert draft["models"]["fam-a-2099-01-01"]["reasoning_profile"] == "prof-a"
    assert draft["models"]["fam-b-2099-01-01"]["reasoning_profile"] == "prof-b"
    assert "reasoning_profile" not in draft["models"]["unrelated-x"]
