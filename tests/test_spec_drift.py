"""Spec-drift tripwire tests.

The recurring review finding was spec drift:
specs describing code that has since changed. These tests make the
mechanically-checkable contracts drift-LOUD instead of waiting for
the next hand review:

- spec 020's public import list == llmkit.__all__ exactly
- spec 100's ClientConfig sketch == the real dataclass defaults
- current_state.md's version == pyproject.toml's version

Deliberately NOT checked here: ``llmkit.__version__`` -- its
resolution order (importlib.metadata first, then pyproject) makes it
install-state dependent, which is not a documentation-drift
question. The two *documents* are compared instead.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import llmkit
from llmkit.client_config import ClientConfig

_REPO = Path(__file__).resolve().parent.parent
_SPEC_020 = _REPO / "specs" / "020_public_surface.md"
_SPEC_100 = _REPO / "specs" / "100_client_config.md"
_PYPROJECT = _REPO / "pyproject.toml"
_CURRENT_STATE = _REPO / "current_state.md"


def _names_from_spec_import_block(spec_text: str) -> set[str]:
    """Extract identifiers from spec 020's root import block.

    Finds the first ```python fence whose first line is
    ``from llmkit import (`` and collects bare identifiers up to the
    closing paren, stripping trailing ``# comment`` annotations.
    """
    m = re.search(r"```python\nfrom llmkit import \((.*?)\)\n```", spec_text, re.DOTALL)
    assert m is not None, "spec 020 root import block not found"
    names = set()
    for raw_line in m.group(1).splitlines():
        line = raw_line.split("#", 1)[0].strip().rstrip(",")
        if not line or line.startswith("#"):
            continue
        assert re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", line), (
            f"unparseable entry in spec 020 import block: {raw_line!r}"
        )
        names.add(line)
    return names


def test_public_surface_matches_spec_020():
    """llmkit.__all__ and spec 020's root import list are the same set.

    A name added to one but not the other is spec drift -- the exact
    class of finding the review rounds kept catching by hand.
    """
    spec_names = _names_from_spec_import_block(_SPEC_020.read_text())
    actual = set(llmkit.__all__)
    missing_from_spec = actual - spec_names
    missing_from_all = spec_names - actual
    assert not missing_from_spec, (
        f"names in __all__ but not in spec 020: {sorted(missing_from_spec)}"
    )
    assert not missing_from_all, (
        f"names in spec 020 but not in __all__: {sorted(missing_from_all)}"
    )


def test_client_config_defaults_match_spec_100():
    """spec 100's ClientConfig sketch mirrors the real dataclass.

    Field names AND defaults must match. A default changed in code
    without the spec sketch (or vice versa) fails here.
    """
    spec_text = _SPEC_100.read_text()
    m = re.search(
        r"@dataclass\nclass ClientConfig:.*?```\n",
        spec_text,
        re.DOTALL,
    )
    assert m is not None, "spec 100 ClientConfig dataclass sketch not found"
    sketch: dict[str, str] = {}
    for line in m.group(0).splitlines():
        fm = re.match(r"    ([a-z_]+): [^=]+ = (.+)$", line.strip() and line)
        if fm:
            sketch[fm.group(1)] = fm.group(2).strip()

    actual_fields = {f.name: f for f in dataclasses.fields(ClientConfig)}
    assert set(sketch) == set(actual_fields), (
        f"field-set drift: sketch-only={sorted(set(sketch) - set(actual_fields))}, "
        f"code-only={sorted(set(actual_fields) - set(sketch))}"
    )

    _LITERAL = {"None": None, "True": True, "False": False}
    for name, spec_default in sketch.items():
        field = actual_fields[name]
        if spec_default.startswith("field(default_factory="):
            assert field.default_factory is not None, (
                f"{name}: spec says default_factory, code has a plain default"
            )
        else:
            expected = _LITERAL[spec_default] if spec_default in _LITERAL else (
                float(spec_default) if "." in spec_default else int(spec_default)
            )
            assert field.default == expected, (
                f"{name}: spec 100 says default={spec_default!r}, "
                f"code has {field.default!r}"
            )


def test_version_matches_between_pyproject_and_current_state():
    """pyproject.toml's [project] version == current_state.md's Version line.

    Both are documents a reader uses to answer "what version is
    this?" -- they must agree. (Same extraction regex as
    llmkit._resolve_version's pyproject fallback.)
    """
    py_text = _PYPROJECT.read_text(encoding="utf-8")
    m = re.search(
        r"^\[project\].*?^\s*version\s*=\s*[\"']([^\"']+)[\"']",
        py_text,
        re.MULTILINE | re.DOTALL,
    )
    assert m is not None, "pyproject.toml [project] version not found"
    py_version = m.group(1)

    cs_text = _CURRENT_STATE.read_text(encoding="utf-8")
    m2 = re.search(r"\*\*Version:\*\* v?([0-9][0-9A-Za-z.]*)", cs_text)
    assert m2 is not None, "current_state.md Version line not found"
    cs_version = m2.group(1)

    assert py_version == cs_version, (
        f"version drift: pyproject.toml={py_version}, "
        f"current_state.md={cs_version}"
    )