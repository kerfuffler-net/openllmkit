"""Pins for the onnx io-contract guard faces.

Pure calls -- no onnxruntime session needed; the guarded helpers
import without the [onnx] extra, so these faces run everywhere the
core suite runs.
"""

from __future__ import annotations

import pytest

from llmkit.errors import LLMKitConfigurationError
from llmkit.providers.onnx.embed_io import (
    _load_tokenizer,
    _require_param,
    _require_text_tensor_names,
)


def test_require_param_refuses_missing_and_mistyped():
    # The io-param read face: a missing key and a wrong-typed value
    # refuse typed; a well-formed param passes through unchanged.
    with pytest.raises(LLMKitConfigurationError, match="io param 'resize'"):
        _require_param({}, "resize", int, "image_resize_normalize")
    with pytest.raises(LLMKitConfigurationError, match="io param 'mean'"):
        _require_param({"mean": 5}, "mean", list, "image_resize_normalize")
    # bool is an int subclass -- a JSON `true` must never act as 1.
    with pytest.raises(
        LLMKitConfigurationError, match="must be int, got bool"
    ):
        _require_param({"resize": True}, "resize", int, "image_resize_normalize")
    with pytest.raises(
        LLMKitConfigurationError, match="must be int or float, got str"
    ):
        _require_param({"scale": "x"}, "scale", (int, float), "image_resize_normalize")
    assert _require_param({"resize": 448}, "resize", int, "t") == 448


def test_require_int_param_faces():
    from llmkit.providers.onnx.embed_io import _require_int_param

    assert _require_int_param({}, "max_length", 512, "bert_wordpiece") == 512
    assert _require_int_param({"max_length": 64}, "max_length", 512, "t") == 64
    for bad in (True, "64"):
        with pytest.raises(
            LLMKitConfigurationError, match="io param 'max_length' must be int"
        ):
            _require_int_param({"max_length": bad}, "max_length", 512,
                               "bert_wordpiece")


def test_tokenizer_load_failure_is_typed():
    # A missing/corrupt tokenizer.json wraps its loader exception into
    # the configuration error (never a bare FileNotFoundError).
    with pytest.raises(
        LLMKitConfigurationError, match="tokenizer load failed"
    ):
        _load_tokenizer("/nonexistent/path/tokenizer.json")


def test_text_tensor_names_contract():
    # The text-embed tensor contract: the plural form with >= 2 entries.
    with pytest.raises(LLMKitConfigurationError, match="tensor.names"):
        _require_text_tensor_names({"name": "input_ids"}, "m1")
    with pytest.raises(LLMKitConfigurationError, match="tensor.names"):
        _require_text_tensor_names({"names": ["input_ids"]}, "m1")
    names = _require_text_tensor_names(
        {"names": ["input_ids", "attention_mask"]}, "m1")
    assert names == ["input_ids", "attention_mask"]


class _FakeInput:
    def __init__(self, name: str, shape: list) -> None:
        self.name = name
        self.shape = shape


def test_whisper_graph_naming_and_scalar_faces():
    from llmkit.providers.onnx.whisper_kv_cache import WhisperKVCache

    class _NoConvention:
        def get_inputs(self):
            return []

        def get_outputs(self):
            return []

    with pytest.raises(LLMKitConfigurationError, match="does not follow"):
        WhisperKVCache(_NoConvention())

    class _NoScalars:
        def get_inputs(self):
            return [
                _FakeInput("past_key_values.0.decoder.key", [1, 6, 128, 64]),
                _FakeInput("past_key_values.0.decoder.value", [1, 6, 128, 64]),
            ]

        def get_outputs(self):
            return [_FakeInput("present.0.decoder.key", None)]

    with pytest.raises(LLMKitConfigurationError, match="scalar input"):
        WhisperKVCache(_NoScalars())


def test_whisper_graph_logits_face():
    from llmkit.providers.onnx.whisper_kv_cache import WhisperKVCache

    class _NoLogits:
        def get_inputs(self):
            return [
                _FakeInput("past_key_values.0.decoder.key", [1, 6, 128, 64]),
                _FakeInput("past_key_values.0.decoder.value", [1, 6, 128, 64]),
                _FakeInput("input_ids", [-1, -1]),
                _FakeInput("encoder_hidden_states", [-1, -1]),
                _FakeInput("use_cache_branch", [-1]),
            ]

        def get_outputs(self):
            return [_FakeInput("present.0.decoder.key", None)]

    # past/present naming AND the scalar inputs hold, so only the
    # missing logits output refuses.
    with pytest.raises(LLMKitConfigurationError, match="'logits' output"):
        WhisperKVCache(_NoLogits())


def test_mel_filterbank_missing_key_refuses_typed():
    from llmkit.providers.onnx.whisper_mel import _mel_fb

    # The bundled asset exists; asking for a key it does not carry
    # refuses with the configuration error (never a bare ValueError).
    with pytest.raises(LLMKitConfigurationError, match="no mel filterbank"):
        _mel_fb(64)


def test_mel_filterbank_missing_file_refuses_typed(monkeypatch, tmp_path):
    from llmkit.providers.onnx.whisper_mel import _mel_fb

    # The installation-integrity face: a missing bundled asset refuses
    # with the configuration error (never a bare FileNotFoundError).
    monkeypatch.setattr(
        "llmkit.providers.onnx.whisper_mel.Path",
        lambda _base="": tmp_path / "nowhere" / "mel_filters.npz",
    )
    with pytest.raises(LLMKitConfigurationError, match="mel filterbank"):
        _mel_fb(80)

# -- io.input.tensor: the contract checks EVERY named feed --------------------


def _fake_sess_for_contract(feeds):
    """A session double for the tensor contract: get_inputs() faces
    stand in for ORT's NodeArg with .name/.type/.shape; the validator
    reads only those."""
    from types import SimpleNamespace

    sess = SimpleNamespace()
    sess.get_inputs = lambda: [
        SimpleNamespace(name=n, type=t, shape=s) for n, t, s in feeds
    ]
    sess.get_outputs = lambda: [SimpleNamespace(name="embed", shape=[-1, 512])]
    return sess


def _contract_api():
    from llmkit.providers.onnx.embedding_api import OnnxEmbeddingApi

    return OnnxEmbeddingApi.__new__(OnnxEmbeddingApi)


def test_tensor_contract_checks_every_feed_dtype():
    # A wrong dtype on a NON-FIRST feed of the multi-feed triple must
    # refuse: the contract declares one dtype carrying to every fed
    # tensor.
    api = _contract_api()
    sess = _fake_sess_for_contract([
        ("input_ids", "tensor(int64)", []),
        ("attention_mask", "tensor(float)", []),
    ])
    io = {"input": {"tensor": {
        "names": ["input_ids", "attention_mask"], "dtype": "int64"}},
        "output": {"select": "embed"}}
    with pytest.raises(LLMKitConfigurationError, match="attention_mask"):
        api._validate_tensor_contract("m", sess, io)


def test_tensor_contract_checks_every_feed_shape():
    # A wrong static dim on a NON-FIRST feed refuses with the feed
    # named: per-feed shape checks, not feed_names[0] only.
    api = _contract_api()
    sess = _fake_sess_for_contract([
        ("input_ids", "tensor(int64)", [-1, 512]),
        ("attention_mask", "tensor(int64)", [-1, 128]),
    ])
    io = {"input": {"tensor": {
        "names": ["input_ids", "attention_mask"],
        "dtype": "int64", "shape": ["batch", 512]}},
        "output": {"select": "embed"}}
    with pytest.raises(LLMKitConfigurationError, match="attention_mask"):
        api._validate_tensor_contract("m", sess, io)


def test_tensor_contract_accepts_a_well_formed_multi_feed():
    api = _contract_api()
    sess = _fake_sess_for_contract([
        ("input_ids", "tensor(int64)", [-1, 512]),
        ("attention_mask", "tensor(int64)", [-1, 512]),
        ("token_type_ids", "tensor(int64)", [-1, 512]),
    ])
    io = {"input": {"tensor": {
        "names": ["input_ids", "attention_mask", "token_type_ids"],
        "dtype": "int64", "shape": ["batch", 512]}},
        "output": {"select": "embed"}}
    api._validate_tensor_contract("m", sess, io)  # no raise


def test_embed_doors_refuse_bare_shapes():
    """Batch shape is a list, never a bare string/bytes: a bare str
    would iterate character by character (one embedding per char), a
    bare bytes is one image, not a batch. Both doors refuse typed
    before the element gates."""
    from llmkit.providers.onnx import OnnxProvider
    from llmkit.errors import LLMKitRequestError

    # Both bare-shape gates fire before any contract lookup: a bare
    # instance is enough. The EMPTY bare faces refuse too -- they
    # must not ride the empty-list return.
    p = OnnxProvider.__new__(OnnxProvider)
    with pytest.raises(LLMKitRequestError, match="pass a list"):
        p.embed("tiny-text", "hello")
    with pytest.raises(LLMKitRequestError, match="pass a list"):
        p.embed("tiny-text", "")
    with pytest.raises(LLMKitRequestError, match="pass a list of them"):
        p.embed_images("tiny-embed", b"x")
    with pytest.raises(LLMKitRequestError, match="pass a list of them"):
        p.embed_images("tiny-embed", b"")


def test_recipe_string_params_refuse_wrong_typed_values():
    """The prefix reads gate their recipe values: a number, a list, or
    a dict where a string prefix belongs refuses typed, never a
    silent str() coercion that embeds quietly wrong vectors."""
    from llmkit.providers.onnx.embed_io import resolve_input_prefix

    with pytest.raises(LLMKitConfigurationError, match="must be a string"):
        resolve_input_prefix({"special_token": 123}, None)
    with pytest.raises(LLMKitConfigurationError, match="must be a string"):
        resolve_input_prefix({"query_prefix": ["x"]}, "query")
    assert resolve_input_prefix({"query_prefix": "q: "}, "query") == "q: "


def test_guess_media_type_honest_fallback():
    """An unrecognized extension rides the honest generic label, not a
    wrong image/png face (a bmp/tiff/avif file advertised as PNG
    produces provider-side rejection noise instead of the clear
    local face)."""
    from llmkit.cli_helpers.images import guess_media_type

    assert guess_media_type("a.png") == "image/png"
    assert guess_media_type("a.jpeg") == "image/jpeg"
    assert guess_media_type("a.bmp") == "application/octet-stream"
    assert guess_media_type("noext") == "application/octet-stream"


def test_recipe_io_block_shape_gates_refuse_typed(monkeypatch):
    """The load-time recipe reader gates the io BLOCK and its
    input/output sub-blocks: a scalar io block ('io': 'clip') or a
    scalar sub-block refuses typed at load, never a bare
    AttributeError escaping a later call."""
    from types import SimpleNamespace

    from llmkit.model_info_parse import SCHEMA_VERSION
    from llmkit.providers.onnx import provider as onnx_mod

    def _mk(raw):
        monkeypatch.setattr(
            onnx_mod, "json",
            SimpleNamespace(load=lambda f: raw), raising=False)
        return onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)

    for bad_io in ("clip", {"input": "x"}, {"output": 7}):
        raw = {
            "schema_version": SCHEMA_VERSION,
            "models": {"bad-io": {"task": "embedding", "io": bad_io}},
        }
        with pytest.raises(LLMKitConfigurationError, match="mapping"):
            _mk(raw)._load_recipes()


def test_unknown_transform_refuses_typed_like_the_postprocess_half():
    """The transform dispatch face mirrors resolve_postprocess_row: an
    absent or non-string name, or a name the registry does not know,
    refuses typed with the known set -- never the bare KeyError a
    dict index rides."""
    from llmkit.providers.onnx.embed_io import (
        TRANSFORMS,
        resolve_transform_row,
    )

    io = {"modality": "text"}
    with pytest.raises(
        LLMKitConfigurationError, match="must name a registry",
    ):
        resolve_transform_row("", io, "m", "input")
    with pytest.raises(
        LLMKitConfigurationError, match="must name a registry",
    ):
        resolve_transform_row(None, io, "m", "input")
    with pytest.raises(
        LLMKitConfigurationError, match="unknown io.input.transform",
    ):
        resolve_transform_row("no_such_transform", io, "m", "input")
    assert (
        resolve_transform_row("bert_wordpiece", io, "m", "input")
        is TRANSFORMS["bert_wordpiece"]
    )
