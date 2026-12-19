"""tools/bundle_probe.py -- behavior probe for reasoning levels (mode `probe`).

Question it answers: does each reasoning level the bundle claims actually change behavior
(the no-placebo law)? Pure core pinned here; the network layer is thin.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools" / "bundle_probe.py"


def _mod():
    spec = importlib.util.spec_from_file_location("bundle_probe", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_extract_reasoning_tokens():
    m = _mod()
    resp = {"usage": {"completion_tokens_details": {"reasoning_tokens": 512}}}
    assert m.extract_reasoning_tokens(resp) == 512
    assert m.extract_reasoning_tokens({"usage": {}}) is None
    assert m.extract_reasoning_tokens({}) is None


def test_request_body_shape():
    m = _mod()
    b = m.request_body("gpt-5.5", "high", "think", 6000)
    assert b["model"] == "gpt-5.5" and b["reasoning_effort"] == "high"
    assert b["max_completion_tokens"] == 6000
    assert b["messages"] == [{"role": "user", "content": "think"}]


def test_summarize_min_median_max_and_skips_none():
    m = _mod()
    s = m.summarize({"low": [100, 300, None, 200], "high": [None]})
    assert s["low"] == {"n": 3, "min": 100, "median": 200, "max": 300}
    assert s["high"]["n"] == 0 and s["high"]["median"] is None


def test_indistinct_flags_a_higher_level_that_does_not_exceed_the_lower():
    m = _mod()
    order = ["low", "medium", "high", "xhigh"]
    s = m.summarize({"low": [300, 330], "medium": [512, 512], "high": [512, 512], "xhigh": [512, 520]})
    pairs = m.indistinct(order, s, tol=0.15)
    assert [(a, b) for a, b, _ in pairs] == [("medium", "high"), ("high", "xhigh")]


def test_indistinct_empty_when_levels_scale():
    m = _mod()
    order = ["low", "medium", "high"]
    s = m.summarize({"low": [100, 110], "medium": [300, 320], "high": [900, 1000]})
    assert m.indistinct(order, s, tol=0.15) == []


def test_indistinct_skips_levels_without_data():
    m = _mod()
    s = m.summarize({"low": [100], "medium": [None], "high": [500]})
    assert m.indistinct(["low", "medium", "high"], s, tol=0.15) == []


def test_off_level_must_be_zero():
    m = _mod()
    s = m.summarize({"none": [0, 0], "low": [100]})
    assert m.off_is_exact(s, "none") is True
    s2 = m.summarize({"none": [0, 40], "low": [100]})
    assert m.off_is_exact(s2, "none") is False


def test_render_names_the_model_and_the_verdict():
    m = _mod()
    s = m.summarize({"low": [300], "medium": [512], "high": [512]})
    out = m.render("gpt-x", ["low", "medium", "high"], s, m.indistinct(["low", "medium", "high"], s))
    assert "gpt-x" in out and "medium" in out and "high" in out
    assert "INDISTINCT" in out


def test_responses_mode_body_and_extraction():
    m = _mod()
    b = m.request_body("o3-pro-2025-06-10", "high", "think", 3000, responses=True)
    assert b == {"model": "o3-pro-2025-06-10", "input": "think",
                 "reasoning": {"effort": "high"}, "max_output_tokens": 3000}
    resp = {"usage": {"output_tokens_details": {"reasoning_tokens": 77}}}
    assert m.extract_reasoning_tokens(resp) == 77
