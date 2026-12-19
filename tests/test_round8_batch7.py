"""CLI media I/O and argument resolution."""
from __future__ import annotations

import argparse
import os

import pytest


# -- M29: an empty env value is "no value", never a model ---------------------------------

@pytest.mark.parametrize("capability,env,attr", [
    ("complete", "LLMKIT_MODEL", "model"),
    ("chat", "LLMKIT_MODEL", "model"),
    ("embed", "LLMKIT_EMBED_MODEL", "embed_model"),
    ("transcribe", "LLMKIT_TRANSCRIBE_MODEL", "transcribe_model"),
    ("speak", "LLMKIT_SPEAK_MODEL", "speak_model"),
])
def test_resolve_model_treats_an_empty_env_as_unset(monkeypatch, capability, env, attr):
    from llmkit.cli_client import resolve_model

    monkeypatch.setenv(env, "")
    args = argparse.Namespace(model=None, embed_model=None, transcribe_model=None, speak_model=None)
    assert resolve_model(args, capability=capability) is None


def test_resolve_model_still_prefers_the_flag_then_a_real_env(monkeypatch):
    from llmkit.cli_client import resolve_model

    monkeypatch.setenv("LLMKIT_MODEL", "mock/env")
    assert resolve_model(argparse.Namespace(model=None), capability="complete") == "mock/env"
    assert resolve_model(argparse.Namespace(model="mock/flag"), capability="complete") == "mock/flag"


# -- M30: estimate --exact can be pointed at a provider with --provider --------------------

def test_estimate_accepts_a_provider_flag():
    from llmkit.cli_parser import build_parser

    ns = build_parser().parse_args(["estimate", "--exact", "--provider", "openai", "hello"])
    assert ns.provider == "openai"


# -- M36 / M37: one bounded audio reader, no stat-then-read ---------------------------------

def test_read_audio_file_reads_within_the_cap(tmp_path):
    from llmkit.cli_helpers.audio import read_audio_file

    f = tmp_path / "a.wav"
    f.write_bytes(b"RIFFdata")
    assert read_audio_file(str(f)) == (b"RIFFdata", None)


def test_read_audio_file_refuses_over_the_cap(tmp_path):
    from llmkit.cli_helpers.audio import read_audio_file

    f = tmp_path / "big.wav"
    f.write_bytes(b"x" * 11)
    data, err = read_audio_file(str(f), max_bytes=10)
    assert data is None and "max_audio_bytes=10" in err


def test_read_audio_file_never_stats_the_file(tmp_path, monkeypatch):
    from llmkit.cli_helpers.audio import read_audio_file

    def no_stat(path):
        raise AssertionError("stat-then-read is a race; read bounded instead")

    monkeypatch.setattr(os.path, "getsize", no_stat)
    f = tmp_path / "a.wav"
    f.write_bytes(b"abc")
    assert read_audio_file(str(f))[0] == b"abc"


def test_read_audio_file_reports_a_missing_file(tmp_path):
    from llmkit.cli_helpers.audio import read_audio_file

    data, err = read_audio_file(str(tmp_path / "nope.wav"))
    assert data is None and "nope.wav" in err


def test_default_audio_cap_is_the_client_config_default():
    from llmkit.client_config import ClientConfig
    import llmkit.cli_helpers.audio as audio

    assert audio.default_cap() == ClientConfig.max_audio_bytes


def test_cmd_transcribe_uses_the_helper(tmp_path, monkeypatch, capsys):
    from llmkit.cli_commands import run as cli_run
    from llmkit.cli_helpers.cli_call import EXIT_USAGE_ERROR

    f = tmp_path / "big.wav"
    f.write_bytes(b"x" * 20)
    monkeypatch.setattr("llmkit.cli_helpers.audio.default_cap", lambda: 10)
    # config rides the namespace the CLI builds (resolve_model reads
    # the model axes off it): the model gate runs before the reads, so
    # the helper's cap face fires behind a resolvable model.
    args = argparse.Namespace(audio=[str(f)],
                              config=argparse.Namespace(transcribe_model="onnx/whisper-tiny"),
                              language=None, json=False, debug=False)
    assert cli_run.cmd_transcribe(args) == EXIT_USAGE_ERROR
    assert "max_audio_bytes=10" in capsys.readouterr().err


# -- L17: one image-count cap -----------------------------------------------------------

def test_image_count_cap_is_one_constant(monkeypatch):
    from llmkit.cli_helpers import images
    from llmkit.cli_helpers.complete import load_complete_images

    assert images.MAX_IMAGES == 4
    monkeypatch.setattr(images, "MAX_IMAGES", 2)
    args = argparse.Namespace(images=["a.png", "b.png", "c.png"])
    blocks, err = load_complete_images(args)
    assert blocks == []
    assert err is not None

def test_resolve_model_documented_aliases_read_llmkit_model(monkeypatch):
    from llmkit.cli_client import resolve_model
    from llmkit.cli_options import ProviderOptions

    monkeypatch.setenv("LLMKIT_MODEL", "mock/axis")
    for cap in ("chat", "complete", "estimate"):
        assert resolve_model(ProviderOptions(), capability=cap) == "mock/axis"


def test_resolve_model_refuses_unknown_capability():
    from llmkit import LLMKitConfigurationError
    from llmkit.cli_client import resolve_model
    from llmkit.cli_options import ProviderOptions

    with pytest.raises(LLMKitConfigurationError, match="translate"):
        resolve_model(ProviderOptions(), capability="translate")
