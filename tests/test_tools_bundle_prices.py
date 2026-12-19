"""tools/bundle_prices.py -- pricing-PAGE extraction, the confirming second signal behind the
LiteLLM feed (plan 2026-10-16_bundle_maintenance_tooling.md). Parsers read raw
served HTML (openai, gemini) or the page grabber's text (anthropic). Fixtures
are REAL page text in tests/fixtures/pricing/; gemini_anchors.txt is the served
page through the tool's own fetch face. A page that yields zero rows is a LOUD
failure, never 'no change'.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "bundle_prices.py"
FIX = Path(__file__).resolve().parent / "fixtures" / "pricing"


def _mod():
    spec = importlib.util.spec_from_file_location("bundle_prices", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _fx(name):
    return (FIX / f"{name}.txt").read_text(errors="ignore")


# ------------------------------------------------------------------ anthropic

def test_anthropic_fixture_prices():
    m = _mod()
    rows = m.parse_anthropic(_fx("anthropic"))
    assert rows["claude-opus-4-5"]["input"] == 5.0
    assert rows["claude-opus-4-5"]["output"] == 25.0
    assert rows["claude-opus-4-5"]["cached"] == 0.5
    assert (rows["claude-haiku-4-5"]["input"], rows["claude-haiku-4-5"]["output"]) == (1.0, 5.0)
    # a row with a footnote glyph between the name and its prices
    assert (rows["claude-opus-4-1"]["input"], rows["claude-opus-4-1"]["output"]) == (15.0, 75.0)
    assert len(rows) >= 10


def test_anthropic_name_to_id_mapping():
    m = _mod()
    txt = "Claude Sonnet 5.5 The best $2 / MTok $10 / MTok $2.50 / MTok $4 / MTok $0.10 / MTok"
    rows = m.parse_anthropic(txt)
    assert list(rows) == ["claude-sonnet-5-5"]
    assert rows["claude-sonnet-5-5"]["cached"] == 0.10


def test_anthropic_tiered_row_is_flagged_not_guessed():
    m = _mod()
    txt = ("Claude Haiku 5.5 For high-volume $0.10 / MTok for prompts up to 100,000 tokens "
           "$0.50 / MTok $0.125 / MTok $0.20 / MTok $0.01 / MTok "
           "$0.50 / MTok for prompts over 100,000 tokens $2.50 / MTok")
    rows = m.parse_anthropic(txt)
    assert rows["claude-haiku-5-5"]["tiered"] is True
    assert rows["claude-haiku-5-5"]["input"] is None


# --------------------------------------------------------------------- openai

def test_openai_fixture_first_table_is_standard_short_context():
    m = _mod()
    rows = m.parse_openai(_fx("openai"))
    assert rows["gpt-6-astra"]["input"] == 10.0
    assert rows["gpt-6-astra"]["cached"] == 1.0
    assert rows["gpt-6-astra"]["output"] == 50.0
    # the later Batch table has gpt-6-astra at 5.00; first occurrence (Standard) must win
    assert len(rows) >= 3


def test_openai_dash_cells_are_skipped_not_misparsed():
    m = _mod()
    txt = "gpt-x $12.50 $1.25 $15.625 $75.00 - - - - gpt-y $1.00 $0.10 $1.25 $5.00 $2.00 $0.20 $2.50 $7.50"
    rows = m.parse_openai(txt)
    assert rows["gpt-x"]["output"] == 75.0
    assert rows["gpt-y"]["output"] == 5.0


# --------------------------------------------------------------------- gemini

def test_gemini_fixture_prices():
    m = _mod()
    rows = m.parse_gemini(_fx("gemini"))
    assert rows["gemini-2.5-flash"]["input"] == 0.30
    assert rows["gemini-2.5-flash"]["output"] == 2.50
    assert len(rows) >= 5


def test_gemini_section_uses_its_own_prices_not_the_neighbours():
    m = _mod()
    txt = ('## Gemini A {% id=&quot;gemini-a&quot; %} desc Paid Tier Input price Free of charge $1.00 '
           'Output price Free of charge $4.00 Context caching price $0.1 '
           '## Gemini B {% id=&quot;gemini-b&quot; %} desc Paid Tier Input price Free of charge $2.00 '
           'Output price Free of charge $8.00 '
           '## Notes {% id=&quot;notes&quot; %} no prices here')
    rows = m.parse_gemini(txt)
    assert (rows["gemini-a"]["input"], rows["gemini-a"]["output"]) == (1.0, 4.0)
    assert (rows["gemini-b"]["input"], rows["gemini-b"]["output"]) == (2.0, 8.0)

def test_gemini_legacy_fixture_unchanged_by_the_anchor_reader():
    m = _mod()
    legacy = _fx("gemini")
    assert not m._GEM_ANCHOR.search(legacy)
    rows = m.parse_gemini(legacy)
    assert rows["gemini-2.5-flash"]["input"] == 0.30
    assert rows["gemini-2.5-flash"]["output"] == 2.50
    assert len(rows) >= 5


def test_gemini_dual_form_merges_identical_ids_to_one_row():
    m = _mod()
    txt = ('{% id=&quot;gemini-dual&quot; %} desc Paid Tier Input price Free of charge $1.00 '
           'Output price Free of charge $3.00\n'
           '## Gemini Dual {#gemini-dual}\n'
           'desc per 1M tokens Input price Free of charge $2.00 Output price $5.00\n'
           '## Gemini Next {#gemini-next}\n'
           'desc Paid Tier Input price Free of charge $4.00 Output price $6.00')
    rows = m.parse_gemini(txt)
    assert (rows["gemini-dual"]["input"], rows["gemini-dual"]["output"]) == (1.0, 3.0)
    assert (rows["gemini-next"]["input"], rows["gemini-next"]["output"]) == (4.0, 6.0)
    assert len(rows) == 2

def test_gemini_anchor_fixture_prices():
    m = _mod()
    rows = m.parse_gemini(_fx("gemini_anchors"))
    assert rows["gemini-4-carbon"]["input"] == 4.0
    assert rows["gemini-4-carbon"]["output"] == 20.0
    assert rows["gemini-4-carbon"]["cached"] == 0.2
    assert rows["gemini-3.8-flash-tts"]["input"] == 0.5
    assert rows["gemini-3.8-flash-tts"]["output"] == 9.0
    assert (rows["gemini-3-pro-image"]["input"],
            rows["gemini-3-pro-image"]["output"]) == (2.0, 12.0)
    assert rows["gemini-decision-2"]["input"] == 0.1
    assert rows["gemini-decision-2"]["output"] is None
    assert "gemma-4" not in rows
    assert "lyria-4" not in rows
    assert "lyria-3-5" not in rows
    assert len(rows) >= 30


# ----------------------------------------------------------------- loud empty

@pytest.mark.parametrize("name", ["parse_anthropic", "parse_openai", "parse_gemini"])
def test_zero_rows_is_a_loud_error(name):
    m = _mod()
    with pytest.raises(ValueError) as ei:
        getattr(m, name)("This page has no prices at all.")
    assert "no price rows" in str(ei.value).lower()


# ------------------------------------------------------------------- compare

def test_compare_pages_to_bundle():
    m = _mod()
    bundle = {
        "same": {"pricing": {"input_per_million": 1.0, "output_per_million": 2.0}},
        "diff": {"pricing": {"input_per_million": 1.0, "output_per_million": 2.0}},
        "unpriced": {},
        "gone-from-page": {"pricing": {"input_per_million": 1.0, "output_per_million": 2.0}},
    }
    page = {
        "same": {"input": 1.0, "output": 2.0, "cached": None, "tiered": False},
        "diff": {"input": 1.0, "output": 3.0, "cached": None, "tiered": False},
        "new-on-page": {"input": 5.0, "output": 6.0, "cached": None, "tiered": False},
        "tiered": {"input": None, "output": None, "cached": None, "tiered": True},
    }
    r = m.compare_page(bundle, page)
    assert [d["id"] for d in r["disagree"]] == ["diff"]
    assert r["disagree"][0]["bundle"] == (1.0, 2.0) and r["disagree"][0]["page"] == (1.0, 3.0)
    assert r["agree"] == 1
    assert r["new_on_page"] == ["new-on-page"]
    assert r["bundle_not_on_page"] == ["gone-from-page"]
    assert r["tiered"] == ["tiered"]


def test_two_signal_rule():
    m = _mod()
    # feed and page both disagree with the bundle -> actionable; one signal only -> report only
    assert m.two_signal({"id": "a"}, feed_ids={"a"}, page_ids={"a"}) == "actionable"
    assert m.two_signal({"id": "a"}, feed_ids={"a"}, page_ids=set()) == "feed-only"
    assert m.two_signal({"id": "a"}, feed_ids=set(), page_ids={"a"}) == "page-only"


# ------------------------------------------------------- grabber selection

def test_grabber_is_the_executable_named_by_the_env_var(tmp_path):
    m = _mod()
    exe = tmp_path / "grabber"
    exe.write_text("#!/bin/sh\n")
    assert m.grabber_exe({"LLMKIT_PAGE_GRABBER": str(exe)}) == str(exe)


def test_grabber_is_never_searched_for_on_path(tmp_path):
    import pytest
    m = _mod()
    with pytest.raises(RuntimeError, match="LLMKIT_PAGE_GRABBER is not set"):
        m.grabber_exe({"PATH": "/usr/bin"})


def test_grabber_naming_a_missing_file_is_loud(tmp_path):
    import pytest
    m = _mod()
    with pytest.raises(RuntimeError, match="is not a file"):
        m.grabber_exe({"LLMKIT_PAGE_GRABBER": str(tmp_path / "nope")})


# ---------------------------------------------- openai: astro-island state

def test_openai_islands_standard_tier_full_model_list():
    """The page text shows 5 models; the full list lives in <astro-island props> attributes
    (Standard / Batch / Flex ... tables). The Standard tier is the one we compare."""
    m = _mod()
    rows = m.parse_openai(_fx("openai_islands"))
    assert len(rows) >= 30
    assert (rows["gpt-5"]["input"], rows["gpt-5"]["cached"], rows["gpt-5"]["output"]) == (1.25, 0.125, 10.0)
    assert (rows["gpt-4o"]["input"], rows["gpt-4o"]["output"]) == (2.5, 10.0)
    assert (rows["gpt-4o-2024-05-13"]["input"], rows["gpt-4o-2024-05-13"]["output"]) == (5.0, 15.0)
    assert rows["gpt-4o-2024-05-13"]["cached"] is None


def test_openai_islands_batch_prices_never_leak_into_standard():
    m = _mod()
    rows = m.parse_openai(_fx("openai_islands"))
    assert rows["gpt-5-mini"]["input"] == 0.25          # batch is 0.125


def test_openai_islands_context_suffix_stripped_and_dash_cells_are_none():
    m = _mod()
    rows = m.parse_openai(_fx("openai_islands"))
    assert "gpt-5.5" in rows and "gpt-5.5 (<272K context length)" not in rows
    assert (rows["gpt-5.5"]["input"], rows["gpt-5.5"]["cached"], rows["gpt-5.5"]["output"]) == (5.0, 0.5, 30.0)
    assert rows["gpt-5.5-pro"]["cached"] is None         # '-' cell
    assert (rows["gpt-5.2-pro"]["input"], rows["gpt-5.2-pro"]["output"]) == (21.0, 168.0)   # 3-value row


def test_openai_islands_without_a_standard_table_is_loud():
    import pytest
    m = _mod()
    html = '<astro-island props="{&quot;tier&quot;:[0,&quot;batch&quot;],&quot;rows&quot;:[1,[]]}" component-export="TextTokenPricingTables"></astro-island>'
    with pytest.raises(ValueError):
        m.parse_openai(html)


@pytest.mark.parametrize("provider,host", [("openai", "developers.openai.com"),
                                           ("gemini", "aistudio.google.com")])
def test_fetch_html_uses_curl_ipv4(monkeypatch, provider, host):
    m = _mod()
    seen = {}
    class R:
        returncode = 0
        stdout = "<html></html>"
        stderr = ""
    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return R()
    monkeypatch.setattr(m.subprocess, "run", fake_run)
    assert m.fetch_page_text(provider) == "<html></html>"
    assert "-4" in seen["cmd"] and any(host in c for c in seen["cmd"])
