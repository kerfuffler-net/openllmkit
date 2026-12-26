"""Onnx-provider pins.

Verified against the tree before pinning: four real and three dismissed.
The embed twins' no-hop path is documented with the measured ms-scale
profile; the whisper graph contract is validated fail-loud at session
build via WhisperKVCache, and the golden tests own that contract where
the model assets exist; the live-truth listing is dismissed below.

No ONNX weights exist on this machine, so every pin is unit-level against
the resolution/loading/listing seams. The real pins:

- the embed path checked Path(tok_rel).exists() against the process
  CWD BEFORE joining model_dir -- a same-named file in the working
  directory shadowed the real tokenizer and bypassed the model_dir
  confinement. Resolution is now model_dir-first and confined
  (_resolve_tokenizer_file via _resolve_within).
- Tokenizer.from_file reloaded the tokenizer for EVERY text in an
  embed batch (ms-scale work per row); one cached loader per resolved
  path now serves the whole batch.
- the transcribe half of the async path ran seconds-scale greedy decode
  directly on the event loop; it now hops to a worker thread.
- _load_recipes raw-loaded onnx_models.json with no schema guard;
  a corrupt file escaped as raw JSONDecodeError. The loader now
  validates schema_version and raises a typed config error on
  corruption (the documented missing-file degrade stays).
- the live-truth listing, dismissed: the listing is LIVE TRUTH by documented,
  test-pinned design (test_onnx_provider.py constructs recipe-less
  .onnx files the glob must advertise; the docstring says live truth,
  not the recipe file). A recipe-less model fails loud at first use,
  which is the fail-closed contract. The guard below pins the
  transcription listing half.
"""

from __future__ import annotations

import asyncio
import json
import threading

import pytest

import llmkit.providers.onnx.embed_io as embed_io
import llmkit.providers.onnx.provider as onnx_provider_mod
from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError
from llmkit.providers.onnx.provider import OnnxProvider


# --- tokenizer resolution is model_dir-first and confined ------------

def test_tokenizer_resolution_prefers_model_dir_over_cwd(tmp_path, monkeypatch):
    model_dir = tmp_path / "m"
    (model_dir / "tok").mkdir(parents=True)
    real = model_dir / "tok" / "tokenizer.json"
    real.write_text("{}", encoding="utf-8")
    cwd_decoy = tmp_path / "cwd"
    (cwd_decoy / "tok").mkdir(parents=True)
    decoy = cwd_decoy / "tok" / "tokenizer.json"
    decoy.write_text("{}", encoding="utf-8")
    monkeypatch.chdir(cwd_decoy)  # a same-named file sits in the CWD
    p = OnnxProvider(model_dir=str(model_dir))
    got = p._resolve_tokenizer_file("tok/tokenizer.json")
    assert got == real
    assert got != decoy


def test_tokenizer_resolution_confines_to_model_dir(tmp_path):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    p = OnnxProvider(model_dir=str(model_dir))
    with pytest.raises(LLMKitRequestError, match="escapes model_dir"):
        p._resolve_tokenizer_file("../outside.json")


def test_tokenizer_resolution_missing_file_fails_loud(tmp_path):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    p = OnnxProvider(model_dir=str(model_dir))
    # missing tokenizer file = broken install.
    with pytest.raises(LLMKitConfigurationError, match="no search"):
        p._resolve_tokenizer_file("absent.json")


# --- one tokenizer load per resolved path -----------------------------

def test_tokenizer_loaded_once_per_path(monkeypatch, tmp_path):
    import tokenizers

    calls = []

    class _FakeTok:
        def encode(self, text):
            class _Enc:
                ids = [5, 6]
                attention_mask = [1, 1]
                type_ids = [0, 0]
            return _Enc()

    def fake_from_file(path):
        calls.append(path)
        return _FakeTok()

    monkeypatch.setattr(
        tokenizers.Tokenizer, "from_file", staticmethod(fake_from_file)
    )
    f = tmp_path / "tokenizer.json"
    f.write_text("{}", encoding="utf-8")
    t1 = embed_io._load_tokenizer(str(f))
    t2 = embed_io._load_tokenizer(str(f))
    assert t1 is t2
    assert calls == [str(f)]


def test_wordpiece_reaches_the_cached_loader(monkeypatch, tmp_path):
    f = tmp_path / "tokenizer.json"
    f.write_text("{}", encoding="utf-8")
    seen = []

    class _FakeTok:
        def encode(self, text):
            class _Enc:
                ids = [5, 6]
                attention_mask = [1, 1]
                type_ids = [0, 0]
            return _Enc()

    def fake_load(path):
        seen.append(path)
        return _FakeTok()

    monkeypatch.setattr(embed_io, "_load_tokenizer", fake_load)
    row = embed_io._transform_bert_wordpiece(
        "hi", {"tokenizer_file": str(f)}, None
    )
    assert row["input_ids"] == [5, 6]
    assert seen == [str(f)]


# --- the transcribe half: the loop is not blocked ------------------------

def test_atranscribe_hops_to_a_worker_thread(tmp_path):
    p = OnnxProvider(model_dir=str(tmp_path))
    main = threading.get_ident()
    seen = {}

    def spy(model, audio, *, options=None):
        seen["thread"] = threading.get_ident()
        return ("text", None, 0.0)

    p.transcribe = spy  # type: ignore[method-assign]
    out = asyncio.run(p.atranscribe("whisper-tiny", b"x"))
    assert out == ("text", None, 0.0)
    assert seen["thread"] != main


# --- the recipe loader is guarded -------------------------------------

def test_corrupt_recipe_file_is_a_typed_error(tmp_path, monkeypatch):
    def bad_load(f):
        raise json.JSONDecodeError("x", "d", 0)

    monkeypatch.setattr(onnx_provider_mod.json, "load", bad_load)
    with pytest.raises(LLMKitConfigurationError):
        OnnxProvider(model_dir=str(tmp_path))


def test_recipe_schema_version_is_guarded(tmp_path, monkeypatch):
    monkeypatch.setattr(
        onnx_provider_mod.json, "load", lambda f: {"models": {}}
    )
    with pytest.raises(LLMKitConfigurationError, match="schema_version"):
        OnnxProvider(model_dir=str(tmp_path))


# --- the listing is live truth -------------------------

def test_transcription_entry_with_tokenizer_still_listed(tmp_path):
    tok_dir = tmp_path / "whisper-tiny"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    p = OnnxProvider(model_dir=str(tmp_path))
    assert "whisper-tiny" in p.list_models()


# --- the timestamp boundary: dual-shape resolution --------------------------

def test_timestamp_boundary_dual_shape_resolution(monkeypatch, tmp_path):
    """[the tokenizer's boundary law] The English checkpoint exports
    strip the timestamp token table entirely (the vocab names nothing
    past <|notimestamps|>; the decoder graph still spans the full
    head), while the multilingual exports name <|0.00|>. The
    reference derives the boundary as the last special id plus one;
    the resolution is dual-shape -- the named token wins, the
    export's own last-named-special carries the derivation, and an
    export carrying neither refuses loud. The decode filter drops
    the timestamp range either way."""
    tokenizers = pytest.importorskip("tokenizers")
    from llmkit.providers.onnx.whisper_tokenizer import (
        WhisperTokenizer as _WT,
    )

    class _FakeTok:
        def __init__(self, named):
            self._named = dict(named)
            self.decoded_ids = None

        def token_to_id(self, token):
            return self._named.get(token)

        def decode(self, ids):
            self.decoded_ids = list(ids)
            return "<decoded>"

    def build(named, stem):
        seen = []

        def fake_from_file(path):
            seen.append(path)
            return _FakeTok(named)

        monkeypatch.setattr(
            tokenizers.Tokenizer, "from_file",
            staticmethod(fake_from_file))
        f = tmp_path / stem
        f.write_text("{}", encoding="utf-8")
        t = _WT(str(f))
        assert seen == [str(f)]
        return t

    multi = {"<|startoftranscript|>": 50257,
             "<|notimestamps|>": 50362, "<|0.00|>": 50363}
    t1 = build(multi, "multi.json")
    assert t1.timestamp_begin == 50363

    en = {"<|startoftranscript|>": 50257,
          "<|transcribe|>": 50358, "<|notimestamps|>": 50362}
    t2 = build(en, "en.json")
    assert t2.timestamp_begin == 50363, \
        "the derived boundary rides the export's own last special"
    assert t2.decode([10, 50363, 50370]) == "<decoded>"
    assert t2._tok.decoded_ids == [10], \
        "the timestamp range drops from the kept ids"
    assert t2.decode([50362]) == "<decoded>"
    assert t2._tok.decoded_ids == [50362], \
        "the boundary keeps every id below it (not a timestamp)"

    neither = {"<|startoftranscript|>": 50257}
    t3 = build(neither, "neither.json")
    with pytest.raises(LLMKitConfigurationError, match="neither"):
        _ = t3.timestamp_begin


def test_embed_tokenizer_file_non_string_recipe_value_refuses_typed(
    monkeypatch,
):
    """A non-string recipe tokenizer_file value refuses typed at the
    embed door (an io-param data-contract face), never a silent
    str()-coercion handing a bogus path to the file resolver."""
    from llmkit.providers.onnx import provider as onnx_mod

    p = onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)
    monkeypatch.setattr(p, "_session_for", lambda m: object())
    monkeypatch.setattr(p, "_io_contract_for", lambda m: {
        "input": {"modality": "text",
                  "transform": "bert_wordpiece",
                  "params": {"tokenizer_file": 42},
                  "tensor": {"names": ["input_ids", "attention_mask"]}},
        "output": {"postprocess": "unit_normalize",
                   "select": 0, "embedding_dim": 3},
    })
    with pytest.raises(LLMKitConfigurationError, match="not a string"):
        p.embed("m", ["hello"])


def test_list_models_skips_a_confinement_escape_and_keeps_the_rest(
    tmp_path, monkeypatch, caplog,
):
    """A junk recipe row whose names refuse the confinement warns and
    skips -- one bad entry never aborts the whole catalog."""
    import logging
    from pathlib import Path

    from llmkit.providers.onnx import provider as onnx_mod

    good = tmp_path / "good-model" / "tokenizer.json"
    good.parent.mkdir()
    good.write_text("{}")
    p = onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)
    p._recipes = {
        "bad-t": {"task": "transcription",
                  "task_config": {"tokenizer": "../escape"}},
        "good-model": {"task": "transcription",
                       "task_config": {"tokenizer": "good-model"}},
    }
    p._model_dir = tmp_path

    def _resolve(*parts):
        joined = "/".join(str(a) for a in parts)
        if "escape" in joined:
            raise LLMKitRequestError(
                "path escapes model_dir (the confinement law)")
        return Path(tmp_path, *parts)

    p._resolve_within = _resolve
    with caplog.at_level(logging.WARNING, logger="llmkit.providers.onnx"):
        listed = p.list_models()
    assert listed == ["good-model"]
    assert any("skipped" in r.message for r in caplog.records)