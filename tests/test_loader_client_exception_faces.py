"""Exception handling at the loader and the client constructor."""
from __future__ import annotations

import json

import pytest

from llmkit import ClientConfig, LLMClient
from llmkit.errors import LLMKitConfigurationError
from llmkit.model_info import SCHEMA_VERSION, ModelInfoLookup


def _file(**extra: object) -> str:
    data: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "provider": "openai",
        "defaults": {},
        "models": {},
    }
    data.update(extra)
    return json.dumps(data)


def test_corrupt_bundle_raises_typed_not_crash(monkeypatch):
    """A corrupt bundle fails LOUD with the TYPED error --
    never an untyped crash, never the silent empty-cache degrade."""
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text",
        lambda self, encoding="utf-8": _file(bogus_section={"x": 1}),
    )
    lookup = ModelInfoLookup("openai")
    with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
        lookup.lookup("gpt-4")


def test_loader_retries_after_a_config_error(monkeypatch):
    """The corrupt read fails LOUD; nothing commits, so the corrected file loads on the next call."""
    state = {"text": _file(bogus_section={"x": 1})}
    monkeypatch.setattr(
        "llmkit.model_info.Path.read_text", lambda self, encoding="utf-8": state["text"]
    )
    lookup = ModelInfoLookup("openai")
    with pytest.raises(LLMKitConfigurationError, match="broken and cannot load"):
        lookup.lookup("gpt-4")
    state["text"] = json.dumps({
        "schema_version": SCHEMA_VERSION, "provider": "openai", "defaults": {},
        "models": {"gpt-4": {"context_window": 8192}},
    })
    info = lookup.lookup("gpt-4")
    assert info is not None and info.context_window == 8192


def test_model_data_dir_resolve_oserror_is_a_typed_config_error(monkeypatch, tmp_path):
    """Path.resolve() can raise OSError; the constructor reports it as a configuration error."""
    import pathlib

    def boom(self, strict=False):
        raise PermissionError("denied")

    cfg = ClientConfig(
        default_provider="mock",
        default_model="mock/helmsman",
        model_data_dir=str(tmp_path),
        model_data_files={"openai": [str(tmp_path / "a.json")]},
    )
    monkeypatch.setattr(pathlib.Path, "resolve", boom)
    with pytest.raises(LLMKitConfigurationError):
        LLMClient(config=cfg)
