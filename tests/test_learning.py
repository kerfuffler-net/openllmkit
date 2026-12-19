"""llmkit learning estimator ("flywheel", moved from a downstream consumer). In memory only.

Learns a per-model-row scale from (raw_estimate, actual_input_tokens) pairs. The raw estimate is
estimate_tokens(text) with NO model (universal scale 1.0), so the window ratio IS the scale and there is
no feedback loop (the original divided by the already-scaled estimate; simulated to settle near
sqrt(boot x true)). Precedence in estimate_tokens: explicit density_scale > learned > bundled row > 1.0.
"""
from __future__ import annotations

import threading

import pytest

import llmkit
from llmkit import estimate_tokens
from llmkit.density import (
    learned_scale, record_actual, reset_learning, seed_scale, set_learning,
    _load_families, _row_match,
)
from llmkit.errors import LLMKitRequestError
from llmkit.learning import scale_for

TEXT = "The quick brown fox jumps over the lazy dog. " * 40


@pytest.fixture(autouse=True)
def _clean():
    reset_learning()
    set_learning(True)
    yield
    reset_learning()
    set_learning(True)


def _raw(text: str = TEXT) -> int:
    return estimate_tokens(text).tokens


def _feed(model: str, ratio: float, n: int, text: str = TEXT) -> None:
    raw = _raw(text)
    for _ in range(n):
        assert record_actual(model, raw, round(raw * ratio)) is True


def test_no_pairs_means_the_bundled_prior():
    base = estimate_tokens(TEXT, "claude-haiku-4-5")
    fam = _load_families()
    bundled = _row_match(fam["models"], "claude-haiku-4-5")[1]
    assert learned_scale("claude-haiku-4-5") == bundled   # bundled prior at n==0 (the module law)
    assert learned_scale("acme-1") is None                # no prior: untouched
    set_learning(False)
    assert estimate_tokens(TEXT, "claude-haiku-4-5") == base


def test_prior_at_n0_direct_scale_for():
    # direct callers of learning.scale_for get the prior, not None,
    # when a bundled/seeded prior exists and no pairs are recorded
    assert scale_for("acme-2", 1.25) == 1.25


def test_unknown_model_learns_after_min_pairs():
    _feed("acme-1", 1.3, 24)
    assert learned_scale("acme-1") is None            # below the 25-pair floor, no prior: untouched
    _feed("acme-1", 1.3, 1)
    assert learned_scale("acme-1") == pytest.approx(1.3, abs=0.01)
    est = estimate_tokens(TEXT, "acme-1")
    assert abs(est.tokens - 1.3 * _raw()) <= 2
    assert est.confidence == "model"


def test_window_keeps_only_the_most_recent_50():
    _feed("acme-2", 1.0, 50)
    _feed("acme-2", 1.5, 50)
    assert learned_scale("acme-2") == pytest.approx(1.5, abs=0.01)


def test_no_feedback_loop_against_a_bundled_prior():
    """The original bug class: with a bundled boot scale (haiku 1.193) and a true scale of 1.0,
    the learned scale must land on 1.0, not part-way."""
    for i in range(120):
        text = TEXT * (1 + i % 3)
        raw = _raw(text)
        record_actual("claude-haiku-4-5", raw, raw)         # true scale 1.0 exactly
    assert learned_scale("claude-haiku-4-5") == pytest.approx(1.0, abs=0.01)
    assert abs(estimate_tokens(TEXT, "claude-haiku-4-5").tokens - _raw()) <= 3


def test_prior_blends_smoothly_then_data_takes_over():
    seed_scale("acme-3", 1.0)                                # prior weight 10
    assert learned_scale("acme-3") == 1.0                    # seeded, no pairs: the seed
    _feed("acme-3", 1.5, 5)
    assert learned_scale("acme-3") == pytest.approx(1.25, abs=0.01)   # 5 prior + 5 data
    _feed("acme-3", 1.5, 5)
    assert learned_scale("acme-3") == pytest.approx(1.5, abs=0.01)    # data fully in at n >= weight


def test_seed_replaces_the_bundled_start_and_counts_as_model_tier():
    seed_scale("acme-4", 1.4)
    est = estimate_tokens(TEXT, "acme-4")
    assert abs(est.tokens - 1.4 * _raw()) <= 2 and est.confidence == "model"
    seed_scale("claude-haiku-4-5", 1.5)
    assert learned_scale("claude-haiku-4-5") == 1.5


def test_ratio_is_clamped():
    _feed("acme-5", 5.0, 30)
    assert learned_scale("acme-5") == 2.0
    _feed("acme-6", 0.05, 30)
    assert learned_scale("acme-6") == 0.5


def test_bad_pairs_are_skipped_not_counted():
    raw = _raw()
    for bad in (
        ("acme-7", 0, 100), ("acme-7", raw, 0), ("acme-7", -5, 10), ("acme-7", 10, 10),   # tiny raw
        ("acme-7", float("nan"), 10), ("acme-7", raw, float("inf")), ("acme-7", True, 10),
        (None, raw, raw), ("", raw, raw),
    ):
        assert record_actual(*bad) is False
    _feed("acme-7", 1.2, 24)
    assert learned_scale("acme-7") is None                  # only the 24 good pairs counted


def test_dated_and_variant_ids_share_the_family_row():
    _feed("claude-haiku-4-5-20251001", 1.1, 30)
    assert learned_scale("anthropic/claude-haiku-4-5") == pytest.approx(1.1, abs=0.01)
    _feed("qwen3.8:27b-mtp-bf16", 1.2, 30)
    assert learned_scale("ollama/qwen3.8:27b") == pytest.approx(1.2, abs=0.01)


def test_explicit_argument_beats_learned():
    unlearned = estimate_tokens(TEXT, "acme-8", density_scale=1.0)
    _feed("acme-8", 1.6, 30)
    assert estimate_tokens(TEXT, "acme-8", density_scale=1.0) == unlearned
    assert estimate_tokens(TEXT, "acme-8").tokens > unlearned.tokens


def test_off_switch_ignores_everything_and_keeps_state():
    _feed("acme-9", 1.3, 30)
    set_learning(False)
    assert learned_scale("acme-9") is None
    assert record_actual("acme-9", _raw(), _raw()) is False
    # learning off + unknown model: exactly the untouched universal estimate (no learned lift)
    assert estimate_tokens(TEXT, "acme-9") == estimate_tokens(TEXT)
    assert estimate_tokens(TEXT, "acme-9").confidence == "universal"
    set_learning(True)
    assert learned_scale("acme-9") == pytest.approx(1.3, abs=0.01)


def test_reset_clears_pairs_and_seeds():
    seed_scale("acme-10", 1.4)
    _feed("acme-10", 1.4, 30)
    reset_learning()
    assert learned_scale("acme-10") is None


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf")])
def test_seed_validates_the_value(bad):
    with pytest.raises(LLMKitRequestError):
        seed_scale("acme-11", bad)


def test_seed_validates_types_and_weight_and_model():
    with pytest.raises(LLMKitRequestError):
        seed_scale("acme-11", True)
    with pytest.raises(LLMKitRequestError):
        seed_scale("acme-11", "1.2")
    with pytest.raises(LLMKitRequestError):
        seed_scale("acme-11", 1.2, weight=0)
    with pytest.raises(LLMKitRequestError):
        seed_scale("", 1.2)


def test_concurrent_recording_is_safe():
    raw = _raw()
    errs: list[BaseException] = []

    def work() -> None:
        try:
            for _ in range(200):
                record_actual("acme-12", raw, round(raw * 1.2))
                learned_scale("acme-12")
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=work) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs
    assert learned_scale("acme-12") == pytest.approx(1.2, abs=0.01)


def test_root_exports_and_learning_module_is_zero_dependency():
    import llmkit.density as density
    for name in ("record_actual", "seed_scale", "learned_scale", "reset_learning", "set_learning"):
        assert name not in llmkit.__all__ and callable(getattr(density, name))
    import llmkit.learning as m
    src = open(m.__file__, encoding="utf-8").read()
    imports = [ln.strip() for ln in src.splitlines() if ln.startswith(("import ", "from "))]
    allowed = ("import math", "import threading", "from collections", "from __future__")
    assert all(i.startswith(allowed) for i in imports), imports


def test_number_overflow_reads_none_not_crash():
    """_number's contract is 'a finite real number, else None': an
    int beyond float space reads as not-a-number, never a bare
    OverflowError out of record()/seed()."""
    import llmkit.learning as m

    assert m._number(10 ** 400) is None
