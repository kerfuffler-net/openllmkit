"""Bundled model-data validation (data/schema drift).

Every ``data/*_models.json`` ships in the wheel and is parsed by
``ModelInfoLookup`` (the capability ladder, pricing, billing taxonomy).
None of the five bundled files
was validated against the schema 2 contract at test time:

- ``onnx_models.json`` previously lacked ``schema_version`` and nested
  ``defaults`` and was silently rejected by the loader on every load --
  capability inference and model lookup for the onnx provider were dead
  through the standard path.
- Mediums: non-canonical capability keys, contradictory exact-entry
  vs prefix-row flags, phi3 default_max_tokens > context_window.

This test is the CI check the aggregator recommended: load every
bundled file through the REAL loader (any parse failure = test
failure) and assert the capability vocabulary is canonical. A
hand-edited data file that breaks the contract now fails the suite
instead of silently degrading at runtime.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmkit.model_info import CAPABILITY_FIELDS, ModelInfoLookup, SCHEMA_VERSION

_DATA_DIR = Path(__file__).resolve().parent.parent / "src" / "llmkit" / "data"


def _bundled_files() -> list[Path]:
    files = sorted(p for p in _DATA_DIR.glob("*_models.json") if p.is_file())
    assert files, f"no bundled model data found under {_DATA_DIR}"
    return files


def _provider_key(path: Path) -> str:
    assert path.name.endswith("_models.json"), path.name
    return path.name[: -len("_models.json")]


BUNDLED = [(p, _provider_key(p)) for p in _bundled_files()]
IDS = [key for _, key in BUNDLED]


@pytest.mark.parametrize("path,key", BUNDLED, ids=IDS)
def test_bundled_file_loads_via_real_loader(path: Path, key: str):
    """The schema 2 loader accepts every bundled file.

    A load failure (missing schema_version, wrong defaults shape,
    malformed caps_prefixes row, non-bool capability) used to leave
    the cache empty with only a WARNING log: empty capability
    defaults and empty billing detection for every model, invisible
    to callers. The loader is the contract; the test pins it.
    """
    lookup = ModelInfoLookup(key)
    lookup._ensure_loaded()  # load_succeeded() is False before any attempt
    assert lookup.load_succeeded() is True, (
        f"{path.name} failed the schema {SCHEMA_VERSION} load: "
        f"empty cache after load attempt (see the WARNING log)"
    )


@pytest.mark.parametrize("path,key", BUNDLED, ids=IDS)
def test_bundled_file_schema_version(path: Path, key: str):
    raw = json.loads(path.read_text(encoding="utf-8"))
    version = raw.get("schema_version")
    # The loader tolerates the numeric-string form; pin the same rule
    # here so a future file doesn't drift to a truthy-but-wrong value.
    if isinstance(version, bool) or version is None:
        pytest.fail(f"{path.name}: schema_version is {version!r}")
    assert int(version) == SCHEMA_VERSION, (
        f"{path.name}: schema_version {version!r} != {SCHEMA_VERSION}"
    )
    # The provider field must agree with the filename (the loader and
    # pricing both key on the filename; a mismatch is a data error).
    assert raw.get("provider", key) == key, (
        f"{path.name}: 'provider' field disagrees with the filename"
    )


@pytest.mark.parametrize("path,key", BUNDLED, ids=IDS)
def test_capability_keys_are_canonical(path: Path, key: str):
    """Every capability key in defaults / caps_prefixes / models
    entries is in the CAPABILITY_FIELDS vocabulary.

    A non-canonical key (e.g. a typo, or a provider-native name like
    the old onnx file's 'complete') is never seen by the capability
    ladder -- it silently resolves to False through the False-fill,
    so the model misadvertises itself with no error anywhere.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    canonical = set(CAPABILITY_FIELDS)
    offenders: list[str] = []

    defaults = raw.get("defaults")
    assert isinstance(defaults, dict) and defaults, (
        f"{path.name}: 'defaults' is missing or not a non-empty dict"
    )
    for k, v in defaults.items():
        if k not in canonical:
            offenders.append(f"defaults.{k}")
        assert isinstance(v, bool), f"{path.name}: defaults.{k} is not a bool"

    for i, row in enumerate(raw.get("caps_prefixes") or []):
        for k in row.get("caps", {}):
            if k not in canonical:
                offenders.append(f"caps_prefixes[{i}].{k}")

    for mid, entry in (raw.get("models") or {}).items():
        for k in (entry or {}).get("capabilities", {}) or {}:
            if k not in canonical:
                offenders.append(f"models.{mid}.capabilities.{k}")

    assert not offenders, (
        f"{path.name}: capability keys outside CAPABILITY_FIELDS: "
        f"{sorted(set(offenders))}"
    )


def test_default_max_tokens_within_context_window():
    """(ollama phi3): a per-model default output cap larger
    than the model's total context window is a data error -- callers
    using default_max_tokens directly would emit invalid requests.
    (The cap is an OUTPUT limit; it can equal the window, not exceed
    it.) Applies to completion-capable models only: embedding-only
    entries (completion: false, or completion absent with embedding
    set) have no output cap, so the field must not be present -- the
    gemini-embedding-001 entry carried a completion default on an
    embedding model)."""
    for path, key in BUNDLED:
        raw = json.loads(path.read_text(encoding="utf-8"))
        for mid, entry in (raw.get("models") or {}).items():
            entry = entry or {}
            caps = entry.get("capabilities") or {}
            completion = caps.get("completion")
            if completion is False or (completion is None and caps.get("embedding")):
                # Embedding-only (or explicitly non-completion) model:
                # a completion output cap is inapplicable data.
                assert "default_max_tokens" not in entry, (
                    f"{path.name}: models.{mid} is not completion-capable "
                    f"but carries default_max_tokens={entry['default_max_tokens']}"
                )
                continue
            ctx = entry.get("context_window")
            dmt = entry.get("default_max_tokens")
            if ctx is not None and dmt is not None:
                assert dmt <= ctx, (
                    f"{path.name}: models.{mid} default_max_tokens "
                    f"({dmt}) > context_window ({ctx})"
                )
