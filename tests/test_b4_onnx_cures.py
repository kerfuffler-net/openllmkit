"""The B4 onnx-correctness cure faces, pinned: the text tensor
contract's names are FEED ROLES and the feeds build by name (the
order never encodes a role), the transcription task_config tokenizer
read is typed, and the postprocess registry rows carry an explicit
contract face -- dispatch rides the row, never the name prefix."""
from __future__ import annotations

import threading

import pytest

from llmkit.errors import LLMKitConfigurationError
from llmkit.providers.onnx.embed_io import (
    POSTPROCESSES,
    _require_text_feed_roles,
)


# -- the feed-role law ------------------------------------------------------


def test_the_canonical_role_list_passes():
    names = _require_text_feed_roles(
        ["input_ids", "attention_mask", "token_type_ids"], "m")
    assert names == ["input_ids", "attention_mask", "token_type_ids"]


def test_a_reordered_contract_rides_the_same_roles():
    # Order carries no role: the feeds dict is keyed BY NAME, so a
    # differently-ordered contract is role-cleared, not wiring.
    got = _require_text_feed_roles(
        ["attention_mask", "token_type_ids", "input_ids"], "m")
    assert set(got) == {"input_ids", "attention_mask", "token_type_ids"}


def test_an_unknown_role_refuses_typed():
    with pytest.raises(LLMKitConfigurationError, match="feed roles"):
        _require_text_feed_roles(["input_ids", "mask_rows"], "m")


def test_the_required_roles_refuse_typed_when_missing():
    with pytest.raises(
        LLMKitConfigurationError, match="input_ids and attention_mask",
    ):
        _require_text_feed_roles(["attention_mask", "token_type_ids"], "m")


def test_embed_refuses_an_unknown_role_contract_wire_through(monkeypatch):
    from llmkit.providers.onnx import provider as onnx_mod

    p = onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)
    monkeypatch.setattr(p, "_session_for", lambda m: object())
    monkeypatch.setattr(
        p,
        "_io_contract_for",
        lambda m: {
            "input": {"modality": "text",
                      "tensor": {"names": ["input_ids", "mask_rows"]}},
            "output": {"postprocess": "unit_normalize", "select": 0},
        },
    )
    with pytest.raises(LLMKitConfigurationError, match="feed roles"):
        p.embed("m", ["hello"])


# -- the feeds order carries no role (the H-row wire face) ------------------


def test_a_reordered_contract_feeds_by_role_not_position(monkeypatch):
    import numpy as np
    from llmkit.providers.onnx import embed_io as embed_io_mod
    from llmkit.providers.onnx import provider as onnx_mod

    class _Spy:
        def run(self, _names, feeds):
            self.feeds = feeds
            n, t = feeds["input_ids"].shape
            return [np.zeros((n, t, 4), dtype="float32")]

    def _rows(text, params, np_):
        return {"input_ids": [2, 2], "attention_mask": [1],
                "token_type_ids": [9]}

    monkeypatch.setitem(embed_io_mod.TRANSFORMS, "bert_wordpiece", _rows)
    p = onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)
    spy = _Spy()
    monkeypatch.setattr(p, "_session_for", lambda m: spy)
    monkeypatch.setattr(
        p,
        "_io_contract_for",
        lambda m: {
            "input": {"modality": "text", "transform": "bert_wordpiece",
                      "tensor": {"names": ["attention_mask", "input_ids"]}},
            "output": {"postprocess": "masked_mean_pool_normalize",
                       "select": 0},
        },
    )
    vecs = p.embed("m", ["hi"])
    # The ids row rode the input_ids KEY -- the contract's role -- not
    # the list's first slot: position never wires a tensor.
    assert spy.feeds["input_ids"].tolist() == [[2, 2]]
    assert spy.feeds["attention_mask"].tolist() == [[1, 0]]
    assert "token_type_ids" not in spy.feeds
    assert len(vecs) == 1


# -- the explicit postprocess contract rows ---------------------------------


def test_the_postprocess_rows_carry_their_contract():
    assert POSTPROCESSES["masked_mean_pool_normalize"].consumes_masks is True
    assert POSTPROCESSES["unit_normalize"].consumes_masks is False
    assert POSTPROCESSES["raw"].consumes_masks is False


def test_the_image_dispatch_refuses_a_mask_row_contract(monkeypatch):
    from llmkit.providers.onnx import provider as onnx_mod

    p = onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)
    monkeypatch.setattr(p, "_session_for", lambda m: object())
    monkeypatch.setattr(
        p,
        "_io_contract_for",
        lambda m: {
            "input": {"modality": "image",
                      "transform": "image_resize_normalize",
                      "tensor": {"name": "pixel_values"}},
            "output": {"postprocess": "masked_mean_pool_normalize",
                       "select": "image_embeds",
                       "embedding_dim": 3},
        },
    )
    with pytest.raises(
        LLMKitConfigurationError, match="consumes mask rows",
    ):
        p.embed_images("m", [b"x"])


# -- the typed transcription task_config ------------------------------------


def test_the_transcription_task_config_tokenizer_read_is_typed(tmp_path):
    from llmkit.providers.onnx import provider as onnx_mod

    (tmp_path / "e.onnx").write_bytes(b"x")
    (tmp_path / "d.onnx").write_bytes(b"x")
    p = onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)

    def _fake_resolve(*args):
        if len(args) >= 2:
            return tmp_path / args[1]
        return tmp_path

    p._resolve_within = _fake_resolve
    p._recipes = {
        "w": {"task": "transcription",
              "task_config": {"encoder": "e.onnx",
                              "decoder": "d.onnx",
                              "tokenizer": 7}},
    }
    p._session_lock = threading.Lock()
    p._transcribers = {}
    with pytest.raises(
        LLMKitConfigurationError, match="tokenizer",
    ):
        p._transcriber_for("w")


def test_the_text_dispatch_refuses_token_level_outputs_unmasked(
    monkeypatch,
):
    import numpy as np
    from llmkit.providers.onnx import embed_io as embed_io_mod
    from llmkit.providers.onnx import provider as onnx_mod

    class _Sess:
        def run(self, _names, _feeds):
            return [np.zeros((1, 7, 4), dtype="float32")]

    def _rows(text, params, np_):
        return {"input_ids": [2], "attention_mask": [1]}

    monkeypatch.setitem(embed_io_mod.TRANSFORMS, "bert_wordpiece", _rows)
    p = onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)
    monkeypatch.setattr(p, "_session_for", lambda m: _Sess())
    monkeypatch.setattr(
        p,
        "_io_contract_for",
        lambda m: {
            "input": {"modality": "text", "transform": "bert_wordpiece",
                      "tensor": {"names": ["input_ids", "attention_mask"]}},
            "output": {"postprocess": "unit_normalize", "select": 0},
        },
    )
    # A mask-free row over a token-level (3-d) output would
    # unit-normalize per token and return per-token garbage rows.
    with pytest.raises(
        LLMKitConfigurationError, match="token-level",
    ):
        p.embed("m", ["hi"])



