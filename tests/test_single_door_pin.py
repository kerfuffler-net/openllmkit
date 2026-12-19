"""One ladder (spec 050): the single-door pin.

Per-model facts (context window, caps, reasoning/sampling flags) are read from the
resolved row, never straight from the bundle. Only model_info, model_info_parse and
model_resolve may call ``get_lookup``. The allowlist below is a CONSCIOUS, documented
set of bundle-level reads (data that is not a per-model ladder field, or a layer that
may not import model_resolve). Adding to it needs the maintainer's explicit approval.
"""
from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "llmkit"

DOORS = {"model_info.py", "model_info_parse.py", "model_resolve.py"}

ALLOWLIST = {
    # provider-level fallthrough default, not a per-model field
    "output_cap.py": "fallthrough_max_tokens (bundle-level default)",
    # error-event billing codes, bundle-level vocabulary
    "providers/anthropic/sse.py": "billing_codes (bundle-level vocabulary)",
    # CLI layer may not import model_resolve (test_cli_public_api_only)
    "cli_helpers/model_parsing.py": "sampling_deprecated flag (CLI public-API contract)",
    # the route-keyed minimum output floor: a bundle-level default
    # (per-wire route spelling), not a per-model ladder field -- the
    # same face that allowlists output_cap.py's fallthrough read
    "providers/openai_responses/convert_responses.py": "minimum_output_cap (bundle-level per-route floor, spec 116)",
}

_CALL = re.compile(r"\bget_lookup\(")


def _offenders() -> list[str]:
    out = []
    for p in sorted(SRC.rglob("*.py")):
        rel = p.relative_to(SRC).as_posix()
        if rel in DOORS or rel in ALLOWLIST:
            continue
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            s = line.strip()
            if s.startswith("#") or s.startswith("import") or s.startswith("from"):
                continue
            if _CALL.search(line):
                out.append(f"{rel}:{n}: {s[:100]}")
    return out


def test_only_the_doors_call_get_lookup():
    assert _offenders() == []


def test_allowlist_entries_still_exist_and_still_need_it():
    for rel in ALLOWLIST:
        p = SRC / rel
        assert p.exists(), f"allowlisted file gone: {rel}"
        assert _CALL.search(p.read_text(encoding="utf-8")), (
            f"{rel} no longer calls get_lookup -- drop it from the allowlist"
        )
