"""embed() on a text model with a batch of different-length texts crashed (found by the live ONNX exercise): the input tensors were padded to the batch max, but the masked-mean-pool postprocess received the
UNPADDED attention-mask rows and np.asarray failed on the ragged list. The masks must be padded like the inputs."""
from __future__ import annotations

import json

import pytest

np = pytest.importorskip("numpy")

from llmkit.providers.onnx import embed_io  # noqa: E402
from llmkit.providers.onnx.provider import OnnxProvider  # noqa: E402

TEXT_RECIPE = {
    "models": {
        "tiny-text": {
            "task": "embedding",
            "io": {
                "input": {
                    "modality": "text",
                    "transform": "bert_wordpiece",
                    "params": {},
                    "tensor": {"names": ["input_ids", "attention_mask", "token_type_ids"], "shape": ["N", "T"], "dtype": "int64"},
                },
                "output": {"select": "last_hidden_state", "postprocess": "masked_mean_pool_normalize", "embedding_dim": 4},
            },
        }
    }
}


class _Out:
    name = "last_hidden_state"


class _FakeSession:
    def __init__(self):
        self.feeds = None

    def get_outputs(self):
        return [_Out()]

    def run(self, _names, feeds):
        self.feeds = feeds
        n, t = feeds["input_ids"].shape
        hidden = np.zeros((n, t, 4), dtype="float32")
        hidden[:, :, 0] = 1.0  # every attended token contributes the same unit direction
        return [hidden]


def _ragged_transform(text, params, np_):
    n = len(str(text))
    return {"input_ids": list(range(1, n + 1)), "attention_mask": [1] * n, "token_type_ids": [0] * n}


def test_a_batch_of_different_length_texts_embeds(tmp_path, monkeypatch):
    monkeypatch.setitem(embed_io.TRANSFORMS, "bert_wordpiece", _ragged_transform)
    p = OnnxProvider(model_dir=str(tmp_path))
    p._recipes = json.loads(json.dumps(TEXT_RECIPE))["models"]
    sess = _FakeSession()
    monkeypatch.setattr(p, "_session_for", lambda model: sess)
    vecs = p.embed("tiny-text", ["a", "abcde", "abc"])
    assert len(vecs) == 3 and all(len(v) == 4 for v in vecs)
    # padded positions must not dilute the pool: all three rows are the same unit vector
    for v in vecs:
        assert v == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)
    assert sess.feeds["attention_mask"].shape == sess.feeds["input_ids"].shape == (3, 5)


STATIC_RECIPE = json.loads(json.dumps(TEXT_RECIPE))
STATIC_RECIPE["models"]["tiny-text"]["io"]["input"]["tensor"]["shape"] = ["N", 4]


def test_a_declared_static_dim_pads_to_the_contract_face(tmp_path, monkeypatch):
    """A contract declaring a static (integer) sequence dim rides it:
    the feeds pad to the declared dim, not to the batch max --
    static-shaped graphs reject short batches at runtime; symbolic
    dims keep the batch-max face."""
    monkeypatch.setitem(embed_io.TRANSFORMS, "bert_wordpiece", _ragged_transform)
    p = OnnxProvider(model_dir=str(tmp_path))
    p._recipes = json.loads(json.dumps(STATIC_RECIPE))["models"]
    sess = _FakeSession()
    monkeypatch.setattr(p, "_session_for", lambda model: sess)
    vecs = p.embed("tiny-text", ["a", "abc"])
    assert len(vecs) == 2 and all(len(v) == 4 for v in vecs)
    # masked pool: padded positions contribute nothing
    for v in vecs:
        assert v == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)
    # The pad target is the CONTRACT dim (4), never the batch max (3).
    assert sess.feeds["input_ids"].shape == (2, 4)
    assert sess.feeds["attention_mask"].shape == (2, 4)


def test_a_row_exceeding_the_static_dim_refuses_typed(tmp_path, monkeypatch):
    """A row the declared dim cannot carry is a contract fault: it
    refuses typed (the transform's max_length disagrees with the
    declared dim) -- it never truncates behind the caller's back."""
    from llmkit.errors import LLMKitConfigurationError

    monkeypatch.setitem(embed_io.TRANSFORMS, "bert_wordpiece", _ragged_transform)
    p = OnnxProvider(model_dir=str(tmp_path))
    p._recipes = json.loads(json.dumps(STATIC_RECIPE))["models"]
    monkeypatch.setattr(p, "_session_for", lambda model: _FakeSession())
    with pytest.raises(LLMKitConfigurationError, match="declares a static"):
        p.embed("tiny-text", ["a", "abcde"])
