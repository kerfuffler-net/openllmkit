"""tools/bundle_calibrate.py -- per-model density scale for the token estimator (plan mode `calibrate`).

Findings behind the design: the stored ground truth equals the live count
endpoint exactly (Anthropic 397/397, OpenAI 352/352), and a one-character message already costs 8 (Anthropic)
or 7 (OpenAI) tokens of framing. Calibrate subtracts
the overhead, fits ONE scale per model against estimate_tokens(density_scale=1.0), reports per-class spread,
and DRAFTS a row. It never edits token_families.json.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "bundle_calibrate.py"


def _mod():
    spec = importlib.util.spec_from_file_location("bundle_calibrate", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _samples(n_real=60, n_syn=30):
    s = [{"name": f"r{i:03d}", "text": "x" * (50 + i), "kind": "real"} for i in range(n_real)]
    s += [{"name": f"s{i:03d}", "text": "y" * (50 + i), "kind": "synthetic"} for i in range(n_syn)]
    return s


def test_stratify_is_deterministic_keeps_kinds_and_caps():
    m = _mod()
    a = m.stratify(_samples(), 30, seed=1)
    b = m.stratify(_samples(), 30, seed=1)
    assert [x["name"] for x in a] == [x["name"] for x in b]
    assert len(a) == 30
    kinds = {x["kind"] for x in a}
    assert kinds == {"real", "synthetic"}
    assert abs(sum(1 for x in a if x["kind"] == "real") - 20) <= 1       # 2:1 proportion kept
    assert len(m.stratify(_samples(), 1000, seed=1)) == 90               # cap above size = all


def test_fit_scale_subtracts_overhead_and_takes_the_median():
    m = _mod()
    # actual = overhead + 1.2 * est exactly -> scale 1.2
    pairs = [(100.0, 8 + 120), (200.0, 8 + 240), (50.0, 8 + 60), (400.0, 8 + 480)]
    f = m.fit_scale(pairs, overhead=8)
    assert f["scale"] == 1.2 and f["n"] == 4


def test_fit_scale_without_overhead_subtraction_would_be_wrong():
    m = _mod()
    pairs = [(10.0, 8 + 12), (10.0, 8 + 12), (10.0, 8 + 12)]
    assert m.fit_scale(pairs, overhead=8)["scale"] == 1.2
    assert m.fit_scale(pairs, overhead=0)["scale"] == 2.0


def test_fit_scale_skips_tiny_estimates_and_nonpositive_actuals():
    m = _mod()
    pairs = [(3.0, 50), (100.0, 5), (100.0, 8 + 110), (100.0, 8 + 110)]
    f = m.fit_scale(pairs, overhead=8)
    assert f["n"] == 2 and f["scale"] == 1.1 and f["skipped"] == 2


def test_fit_scale_reports_spread_and_refuses_nothing_to_fit():
    import pytest
    m = _mod()
    f = m.fit_scale([(100.0, 8 + 100), (100.0, 8 + 140), (100.0, 8 + 120)], overhead=8)
    assert f["p10"] <= f["scale"] <= f["p90"]
    with pytest.raises(ValueError):
        m.fit_scale([(1.0, 3)], overhead=8)


def test_text_class():
    m = _mod()
    assert m.text_class("plain english words here") == "western"
    assert m.text_class("\u4f60\u597d\u4e16\u754c" * 10) == "cjk"
    assert m.text_class("hi \U0001F600\U0001F680\U0001F4A5\U0001F600") == "emoji"


def test_class_disagreement_is_flagged_not_hidden():
    m = _mod()
    per = {"western": {"scale": 1.2, "n": 40}, "cjk": {"scale": 0.8, "n": 12}}
    flags = m.class_flags(1.15, per, tol=0.10)
    assert [f["class"] for f in flags] == ["cjk"]
    assert m.class_flags(1.15, {"western": {"scale": 1.18, "n": 40}}, tol=0.10) == []
    # a class with too few samples is reported as thin, never trusted
    assert m.class_flags(1.15, {"emoji": {"scale": 1.15, "n": 2}}, tol=0.10)[0]["thin"] is True


def test_corpus_sha_changes_with_content_and_order_independent():
    m = _mod()
    a = _samples(3, 2)
    assert m.corpus_sha(a) == m.corpus_sha(list(reversed(a)))
    b = _samples(3, 2)
    b[0]["text"] += "!"
    assert m.corpus_sha(a) != m.corpus_sha(b)


def test_draft_row_is_in_the_dict_form_the_resolver_reads():
    from llmkit.density import _row_scale
    m = _mod()
    row = m.draft_row({"scale": 1.234, "n": 60, "p10": 1.1, "p90": 1.4, "skipped": 0},
                      sha="abc", today="2026-10-16", overhead=8, flags=[])
    assert row["scale"] == 1.234 and row["n"] == 60 and row["corpus_sha"] == "abc"
    assert row["measured_at"] == "2026-10-16" and row["overhead_tokens"] == 8
    assert _row_scale({"claude-x": row}, "anthropic/claude-x-20260101") == 1.234


def test_write_draft_never_touches_token_families(tmp_path):
    m = _mod()
    tf = ROOT / "src" / "llmkit" / "data" / "token_families.json"
    before = tf.read_bytes()
    out = m.write_draft(tmp_path, {"claude-x": {"scale": 1.2, "n": 5}}, today="2026-10-16")
    assert out.parent == tmp_path and json.loads(out.read_text())["models"]["claude-x"]["scale"] == 1.2
    assert tf.read_bytes() == before


def test_provider_of_maps_model_to_count_endpoint_kind():
    import pytest
    m = _mod()
    assert m.provider_of("claude-haiku-4-5") == "anthropic"
    assert m.provider_of("gpt-5") == "openai"
    assert m.provider_of("gemini-3.5-flash") == "gemini"
    with pytest.raises(ValueError):
        m.provider_of("qwen3.8")


def test_two_models_drafted_the_same_day_do_not_overwrite_each_other(tmp_path):
    """Two same-day runs both wrote token_families.draft.<date>.json;
    the second would silently replace the first."""
    m = _mod()
    a = m.write_draft(tmp_path, {"claude-x": {"scale": 1.2, "n": 5}}, today="2026-10-16")
    b = m.write_draft(tmp_path, {"gpt-y": {"scale": 1.0, "n": 5}}, today="2026-10-16")
    assert a != b
    assert json.loads(a.read_text())["models"]["claude-x"]["scale"] == 1.2
    assert json.loads(b.read_text())["models"]["gpt-y"]["scale"] == 1.0
