"""Regression pins for the output cap: data/policy driven.

The converts once hardcoded max_tokens=8192; the value now lives in the bundled
``default_max_tokens`` and the policy is: every provider ALWAYS sends a cap,
resolved bundle value > calculated (10% of the window, clamped) > bundle fallthrough
(see tests/test_round8_output_cap.py for the policy pins). What stays pinned here: an explicit bundle
value parses and serializes, a bad type fails the load, non-completion rows carry no cap, the converts
bake in no literal default, and a caller's max_completion_tokens is routed by model.
"""

from __future__ import annotations

import json
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src" / "llmkit"
_DATA = _SRC / "data"


def _data(provider: str) -> dict:
    return json.loads((_DATA / f"{provider}_models.json").read_text(encoding="utf-8"))




def test_modelinfo_rejects_bad_type():
    """A non-int default_max_tokens fails the load (visible, not silent)."""
    from llmkit.model_read import _parse_model_entry

    try:
        _parse_model_entry("openai", "x", {"default_max_tokens": "big"})
        raise AssertionError("expected ValueError for str default_max_tokens")
    except ValueError:
        pass




def test_no_hardcoded_default_remains_in_converts():
    """Neither convert may bake a numeric max_tokens default anymore —
    the values live in the data files."""
    import re

    for rel in (
        "providers/openai/convert.py",
        "providers/anthropic/convert.py",
    ):
        src = (_SRC / rel).read_text(encoding="utf-8")
        # A hardcoded default would be an assignment/setdefault of a
        # literal int into max_tokens keys outside the named fallback
        # constant (Anthropic's _ANTHROPIC_MAX_TOKENS_FALLBACK).
        for m in re.finditer(
            r"(?:opts\[|opts\.setdefault\()['\"]max(?:_completion)?_tokens['\"]"
            r"\s*[,\)]\s*(\d+)",
            src,
        ):
            raise AssertionError(
                f"{rel}: hardcoded max_tokens default {m.group(1)} — M30 "
                f"regression (defaults must come from the data file)"
            )


# ---------------------------------------------------------------------------
# caller-supplied max_completion_tokens on non-reasoning models
# ---------------------------------------------------------------------------


def test_caller_max_completion_tokens_routed_by_model():
    """M33: a caller's max_completion_tokens is routed via the same key
    selection as max_tokens -- on non-reasoning models it becomes
    max_tokens (previously forwarded verbatim, so the real limit was
    ignored); on reasoning models it stays max_completion_tokens."""
    from llmkit.messages import Message
    from llmkit.providers.openai.convert import _build_payload
    from llmkit.model_info import ModelInfoLookup

    # Reasoning model: key stays max_completion_tokens.
    p = _build_payload(
        "gpt-5.6-sol", [Message("user", "hi")], stream=False,
        options={"max_completion_tokens": 500},
    )
    assert p["max_completion_tokens"] == 500, p
    assert "max_tokens" not in p, p

    # Non-reasoning model: mapped to max_tokens.
    lookup = ModelInfoLookup("openai")
    non1m = next(
        (mid for mid, info in lookup._ensure_loaded().cache.items()
         if info.context_window not in (1048576, None)
         and not info.reasoning_model),
        None,
    )
    assert non1m is not None, "need a non-1M model in the data file"
    p = _build_payload(
        non1m, [Message("user", "hi")], stream=False,
        options={"max_completion_tokens": 777},
    )
    assert p.get("max_tokens") == 777, p
    assert "max_completion_tokens" not in p, p

    # Both keys at once: one cap under two names is a caller mistake, refused
    # loudly instead of letting the later key silently win.
    import pytest
    from llmkit import LLMKitRequestError
    with pytest.raises(LLMKitRequestError, match="max_completion_tokens"):
        _build_payload(
            non1m, [Message("user", "hi")], stream=False,
            options={"max_tokens": 111, "max_completion_tokens": 222},
        )


def test_non_completion_rows_carry_no_output_cap():
    """An output cap is inapplicable to a model that produces no completion text."""
    for provider in ("openai", "anthropic", "gemini", "ollama"):
        for mid, entry in _data(provider)["models"].items():
            if isinstance(entry, dict) and (entry.get("capabilities") or {}).get("completion") is False:
                assert "default_max_tokens" not in entry, f"{provider}/{mid}"


def test_modelinfo_exposes_an_explicit_bundle_cap():
    from llmkit.model_read import _parse_model_entry

    info = _parse_model_entry("openai", "x", {"context_window": 100000, "default_max_tokens": 1234})
    assert info.default_max_tokens == 1234
    assert info.to_dict()["default_max_tokens"] == 1234
