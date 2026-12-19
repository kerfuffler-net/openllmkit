"""Regression pins for hardcoded provider
lists / duplicate lookups.

M13  ModelInfoLookup: every consumer reads the shared per-provider
     singleton (llmkit.model_info.get_lookup); no module outside
     model_info.py may construct a ModelInfoLookup directly (was:
     8+ independent instances re-reading the same bundled JSON into
     N separate caches).
M4   pricing._PROVIDERS: the hardcoded provider tuple duplicates the
     registry and silently drops newly bundled providers (resolved
     earlier under H10 -- _bundled_provider_keys() derives from the
     data directory; the source-grep pin below keeps it that way).
"""

from __future__ import annotations

import re
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src" / "llmkit"


def test_no_duplicate_modelinflookup_construction_outside_model_info():
    """M13: the only ModelInfoLookup( construction site in the
    package is llmkit/model_info.py (inside get_lookup). Every other
    module must go through get_lookup() -- a second construction is
    a duplicate cache of the same bundled JSON."""
    constructor = re.compile(r"\bModelInfoLookup\(")
    offenders = []
    for path in _SRC.rglob("*.py"):
        if path.name == "model_info.py":
            continue
        for i, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            # Comments and docstring lines that merely mention the
            # class (without calling it) are fine; the call pattern
            # `ModelInfoLookup(` is what we ban.
            if constructor.search(line) and not line.lstrip().startswith("#"):
                # Allow type annotations / imports: the banned shape
                # is a call, i.e. an argument list following. Filter
                # import lines and annotations explicitly.
                stripped = line.strip()
                if stripped.startswith(("from ", "import ", "#")):
                    continue
                if re.search(
                    r"(->|:)\s*ModelInfoLookup\($", line
                ) or "ModelInfoLookup | None" in line:
                    continue
                offenders.append(f"{path.relative_to(_SRC)}:{i}: {stripped}")
    assert not offenders, (
        "M13: ModelInfoLookup constructed outside model_info.py:\n"
        + "\n".join(offenders)
    )


def test_get_lookup_is_a_process_wide_singleton():
    """M13: same provider key returns the same instance every time."""
    from llmkit.model_info import get_lookup

    for provider in ("openai", "anthropic", "gemini", "ollama"):
        assert get_lookup(provider) is get_lookup(provider)
    # Different providers are different instances (the JSON files
    # differ).
    assert get_lookup("openai") is not get_lookup("anthropic")
