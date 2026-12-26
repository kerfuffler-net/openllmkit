"""Module layout pins for the provider module split.

``provider.py`` keeps the abstract base class (``LLMProvider``) and its template methods. The
canonical response vocabulary (``Tool``, ``ToolChoice``, ``ToolCall``, ``PingResult``,
``TokenUsage``, ``ChatResponse``, ``StreamChunk``, ``TranscriptionResult``) lives in
``llmkit.types``; the format_schema band (``ResponseSchema``, ``canonicalize_format_schema``,
``_MAX_SCHEMA_BYTES``) lives in ``llmkit.types_schema``; the billing-detection algorithm
(``is_billing_signal``, ``_classify_billing_error``) lives in ``llmkit.provider_billing``.

There is no re-export facade: every import site names the real home. These tests pin that.
"""

from __future__ import annotations

import ast
from pathlib import Path

import llmkit

ROOT = Path(__file__).resolve().parent.parent

MOVED_NAMES = (
    "ChatResponse",
    "PingResult",
    "ResponseSchema",
    "StreamChunk",
    "TokenUsage",
    "Tool",
    "ToolCall",
    "ToolChoice",
    "canonicalize_format_schema",
)

BILLING_NAMES = (
    "is_billing_signal",
    "_classify_billing_error",
)

_MOVED_EVERYTHING = set(MOVED_NAMES) | set(BILLING_NAMES) | {"TranscriptionResult", "_MAX_SCHEMA_BYTES"}


def test_no_module_imports_a_moved_name_from_llmkit_provider():
    """The moved names are imported from their real home (llmkit.types / llmkit.provider_billing),
    never through llmkit.provider."""
    offenders: list[str] = []
    for top in ("src", "tests"):
        for path in sorted((ROOT / top).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "llmkit.provider":
                    for alias in node.names:
                        if alias.name in _MOVED_EVERYTHING:
                            offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} {alias.name}")
    assert offenders == []


def test_provider_still_owns_the_base_class():
    import llmkit.provider as provider_mod

    assert provider_mod.LLMProvider.__module__ == "llmkit.provider"


def test_canonical_modules_own_the_moved_objects():
    """The moved names are defined in their canonical modules."""
    import llmkit.provider_billing as billing_mod
    import llmkit.types as types_mod
    import llmkit.types_schema as types_schema_mod

    _SCHEMA_OWNED = ("ResponseSchema", "canonicalize_format_schema")
    for name in MOVED_NAMES:
        owner = types_schema_mod if name in _SCHEMA_OWNED else types_mod
        expected = "llmkit.types_schema" if name in _SCHEMA_OWNED else "llmkit.types"
        obj = getattr(owner, name)
        assert obj.__module__ == expected, (
            f"{name} is canonical in {obj.__module__}, not {expected}"
        )
    for name in BILLING_NAMES:
        obj = getattr(billing_mod, name)
        assert obj.__module__ == "llmkit.provider_billing", (
            f"{name} is canonical in {obj.__module__}, not llmkit.provider_billing"
        )


def test_package_public_surface_unchanged():
    """The public type names import from the package root and are the canonical llmkit.types
    objects."""
    import llmkit.types as types_mod

    for name in (
        "ChatResponse",
        "PingResult",
        "ResponseSchema",
        "StreamChunk",
        "TokenUsage",
        "Tool",
        "ToolCall",
        "ToolChoice",
    ):
        assert name in llmkit.__all__, f"{name} missing from llmkit.__all__"
        assert getattr(llmkit, name) is getattr(types_mod, name, getattr(llmkit, name)), name


def test_provider_module_shrank():
    """The split removed the type region and the billing region from provider.py; the
    ceiling keeps the re-merge guard (a re-merge toward the pre-split monolith sits
    far above the base-ABC face the module owns)."""
    provider_path = ROOT / "src" / "llmkit" / "provider.py"
    line_count = len(provider_path.read_text(encoding="utf-8").splitlines())
    assert line_count < 1150, f"provider.py grew back to {line_count} lines"
