"""Tests for the onnx provider (spec 106): local image embeddings.

The unit tests run against a TINY generated ONNX graph (a
constant-weight MatMul, ~KB) -- no network, no real CLIP
weights, no download in CI. The real CLIP model is exercised
consumer-side (a downstream validation), not here.

The tiny fixture is generated once per test session into a
tmp dir and shared via the module-level fixture below; its
preprocess recipe lives in a per-test onnx_models.json so the
tests own the whole data story.
"""

from __future__ import annotations

from llmkit.request import CompletionRequest
import json
import threading
from pathlib import Path

import numpy as np
import pytest

# The tiny-graph generator needs the onnx PACKAGE (test-only dep,
# the [onnx] extra); onnxruntime is the runtime dep. Tests skip
# cleanly where either is absent -- CI for the provider runs where
# the extra is installed.
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper

from llmkit.errors import LLMKitConfigurationError, LLMKitRequestError, LLMKitNotSupportedError
from llmkit.providers.onnx import OnnxProvider


def _make_tiny_model(path: Path) -> None:
    """A deterministic 512-dim 'embedder': ReduceMean over spatial
    dims -> MatMul with a fixed-seed weight. Input [N,3,4,4] ->
    output [N,512]."""
    inp = helper.make_tensor_value_info(
        "pixel_values", TensorProto.FLOAT, ["N", 3, 4, 4]
    )
    out = helper.make_tensor_value_info("emb", TensorProto.FLOAT, ["N", 512])
    w = np.random.default_rng(42).standard_normal((3, 512)).astype(np.float32)
    const = helper.make_tensor(
        name="W", data_type=TensorProto.FLOAT, dims=(3, 512),
        vals=w.tobytes(), raw=True,
    )
    reduce_node = helper.make_node(
        "ReduceMean", ["pixel_values"], ["reduced"], axes=[2, 3], keepdims=0
    )
    matmul_node = helper.make_node("MatMul", ["reduced", "W"], ["emb"])
    graph = helper.make_graph(
        [reduce_node, matmul_node], "tiny_embed", [inp], [out], [const]
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)]
    )
    model.ir_version = 8
    onnx.save(model, str(path))


def _make_png(path: Path, size=(8, 8), color=(200, 30, 30)) -> None:
    from PIL import Image

    Image.new("RGB", size, color).save(path)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """A populated model_dir: tiny graph + a tiny PNG fixture +
    a recipe JSON. The recipe resize is 4 here (the tiny graph
    eats 4x4 inputs), exercising that the recipe is DATA."""
    d = tmp_path_factory.mktemp("onnx_models")
    _make_tiny_model(d / "tiny-embed.onnx")
    png = d / "img.png"
    _make_png(png)
    return d


@pytest.fixture()
def provider(model_dir):
    """Factory: an OnnxProvider on the module's model_dir with a
    TEST-OWNED recipe set (the production loader reads llmkit/
    data/onnx_models.json; tests override _recipes post-construction
    so the whole data story -- graph + recipe -- lives in this
    file)."""
    def make(recipe_json):
        p = OnnxProvider(model_dir=str(model_dir))
        # _recipes is the INNER dict (model id -> entry), matching
        # the production loader's .get("models", {}) shape.
        p._recipes = json.loads(recipe_json).get("models", {})
        return p

    return make


RECIPE = json.dumps({
    "models": {
        "tiny-embed": {
            "task": "embedding",
            "io": {
                "input": {
                    "modality": "image",
                    "transform": "image_resize_normalize",
                    "params": {
                        "resize": 4, "center_crop": False,
                        "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
                    },
                    "tensor": {
                        "name": "pixel_values",
                        "shape": ["N", 3, 4, 4],
                        "dtype": "float32",
                    }
                },
                "output": {
                    "select": "emb",
                    "postprocess": "unit_normalize",
                    "embedding_dim": 512
                }
            }
        }
    }
})


class TestConstruction:
    def test_fail_closed_kwargs(self, model_dir):
        with pytest.raises(TypeError):
            OnnxProvider(model_dir=str(model_dir), api_key="nope")

    def test_base_timeout_kwargs_forward(self, model_dir):
        # the ABC-uniform timeout triple: a provider that accepts the
        # base kwargs constructs, and the values land on the instance
        p = OnnxProvider(
            model_dir=str(model_dir), timeout=60.0,
            stream_timeout=1200.0, stream_connect_timeout=3.0,
        )
        assert p.stream_timeout == 1200.0
        assert p.stream_connect_timeout == 3.0

    def test_missing_model_dir_raises(self, tmp_path):
        with pytest.raises(LLMKitConfigurationError, match="model_dir"):
            OnnxProvider(model_dir=str(tmp_path / "nope"))

    def test_env_var_default_when_kwarg_absent(self, model_dir, monkeypatch):
        """LLMKIT_ONNX_MODEL_DIR supplies the default when the
        model_dir kwarg is absent (spec 106); the explicit kwarg
        still wins when both are present."""
        monkeypatch.setenv("LLMKIT_ONNX_MODEL_DIR", str(model_dir))
        p = OnnxProvider()  # env var alone
        assert p._model_dir == model_dir

    def test_kwarg_wins_over_env_var(self, model_dir, tmp_path, monkeypatch):
        monkeypatch.setenv("LLMKIT_ONNX_MODEL_DIR", str(tmp_path))
        p = OnnxProvider(model_dir=str(model_dir))  # explicit wins
        assert p._model_dir == model_dir

    def test_neither_kwarg_nor_env_fail_loud(self, monkeypatch):
        monkeypatch.delenv("LLMKIT_ONNX_MODEL_DIR", raising=False)
        with pytest.raises(LLMKitConfigurationError, match="LLMKIT_ONNX_MODEL_DIR"):
            OnnxProvider()

    def test_list_models_from_dir(self, model_dir, provider):
        p = provider(RECIPE)
        assert p.list_models() == ["tiny-embed"]

    def test_list_models_includes_transcription_models(self, model_dir, provider):
        """A transcription entry's model appears even though its
        encoder/decoder live in a subdirectory (the v1 top-level
        ``*.onnx`` glob alone missed it). The tokenizer.json must
        actually exist for the model to be served."""
        trans_dir = model_dir / "tiny-trans"
        trans_dir.mkdir()
        (trans_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        recipe = json.dumps({"models": {
            "tiny-trans": {
                "task": "transcription",
                "task_config": {
                    "encoder": "encoder_model.onnx",
                    "decoder": "decoder_model_merged.onnx",
                    "tokenizer": "tiny-trans",
                },
            }
        }})
        p = provider(recipe)
        assert p.list_models() == ["tiny-embed", "tiny-trans"]

    def test_list_models_skips_transcription_without_tokenizer(
        self, model_dir, provider
    ):
        """A transcription entry whose tokenizer is absent is not
        servable, so it is not listed (live truth, not recipe file).
        Uses a distinct id so it does not depend on (or leak from)
        the sibling test's ``tiny-trans`` tokenizer file."""
        recipe = json.dumps({"models": {
            "tiny-no-tok": {
                "task": "transcription",
                "task_config": {"tokenizer": "tiny-no-tok"},
            }
        }})
        p = provider(recipe)
        # only the top-level .onnx from the module fixture
        assert p.list_models() == ["tiny-embed"]

    def test_ping_healthy(self, model_dir, provider):
        p = provider(RECIPE)
        assert p.ping()["healthy"] is True


class TestEmbedImages:
    def test_vectors_unit_norm_ordered(self, model_dir, provider):
        p = provider(RECIPE)
        img = (model_dir / "img.png").read_bytes()
        out = p.embed_images("tiny-embed", [img, img])
        assert len(out) == 2
        assert len(out[0]) == 512
        assert out[0] == out[1]  # same bytes, same vector, order kept
        norm = sum(x * x for x in out[0]) ** 0.5
        assert abs(norm - 1.0) < 1e-5  # unit-normalized

    def test_missing_model_file_fail_loud(self, model_dir, provider):
        # Missing onnx files are a broken install ->
        # LLMKitConfigurationError (the corrupt-bundle arm). The id
        # needs a contract so the contract door passes and the
        # session build faces the missing weights.
        p = provider(RECIPE)
        p._recipes["ghost-embed"] = p._recipes["tiny-embed"]
        with pytest.raises(LLMKitConfigurationError, match="model file not found"):
            p.embed_images("ghost-embed", [b"x"])

    def test_missing_recipe_fail_loud(self, model_dir, provider):
        p = provider(json.dumps({"models": {}}))
        with pytest.raises(LLMKitConfigurationError, match="no io contract"):
            p.embed_images("tiny-embed", [b"x"])

    def test_async_surface(self, model_dir, provider):
        import asyncio

        p = provider(RECIPE)
        img = (model_dir / "img.png").read_bytes()
        out = asyncio.run(p.aembed_images("tiny-embed", [img]))
        assert len(out[0]) == 512

    def test_session_built_once_under_concurrency(self, model_dir, provider):
        p = provider(RECIPE)
        built = []
        real = p._session_for

        def counting(model):
            built.append(model)
            return real(model)

        p._session_for = counting  # count attempts, not builds
        img = (model_dir / "img.png").read_bytes()

        barrier = threading.Barrier(8)
        results: list = []

        def worker():
            barrier.wait()
            results.append(p.embed_images("tiny-embed", [img]))

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(results) == 8
        # exactly one session cached per model id
        assert list(p._sessions.keys()) == ["tiny-embed"]


class TestCapabilityRefusals:
    def test_complete_refused_loudly(self, model_dir, provider):
        p = provider(RECIPE)
        with pytest.raises(LLMKitNotSupportedError, match="transcription and synthesis"):
            p.complete(CompletionRequest("tiny-embed", []))

    def test_text_embed_on_an_image_model_is_a_typed_refusal(self, model_dir, provider):
        p = provider(RECIPE)
        with pytest.raises(LLMKitNotSupportedError, match="embed_images"):
            p.embed("tiny-embed", ["text"])

    def test_embed_images_on_a_text_model_is_a_typed_refusal(self, model_dir, provider):
        text_recipe = json.loads(RECIPE)
        io = text_recipe["models"]["tiny-embed"]["io"]
        io["input"]["modality"] = "text"
        p = provider(json.dumps(text_recipe))
        with pytest.raises(LLMKitNotSupportedError, match="embed"):
            p.embed_images("tiny-embed", [b"x"])

    def test_close_clears_sessions(self, model_dir, provider):
        p = provider(RECIPE)
        img = (model_dir / "img.png").read_bytes()
        p.embed_images("tiny-embed", [img])
        assert p._sessions
        p.close()
        assert not p._sessions

    def test_close_clears_transcribers(self, provider):
        # close() clearing _sessions once leaked _transcribers
        # (a transcribe session holds tokenizer + encoder/decoder
        # graphs); it must clear both under the lock.
        p = provider(RECIPE)
        p._transcribers["whisper-tiny"] = object()
        assert p._transcribers
        p.close()
        assert not p._transcribers
        assert not p._sessions

    def test_close_spares_process_global_caches(self, provider):
        # The tokenizer and mel caches are module-level, content-keyed,
        # and shared by every instance in the process: close() tears
        # down its own sessions and leaves the shared caches warm
        # (entries re-load lazily when cold, so teardown would trade
        # another instance's live state for nothing).
        from llmkit.providers.onnx import embed_io
        from llmkit.providers.onnx import whisper_mel

        embed_io._TOKENIZER_CACHE["__pin__"] = object()
        whisper_mel._MEL_CACHE[("__pin__", 80)] = object()
        try:
            provider(RECIPE).close()
            assert "__pin__" in embed_io._TOKENIZER_CACHE
            assert whisper_mel._MEL_CACHE
        finally:
            embed_io.clear_caches()
            whisper_mel.clear_caches()


def test_registry_builds_onnx():
    from llmkit.providers import build_provider

    cls = build_provider.__globals__.get("_REGISTRY_IMPORTS", {})
    assert "onnx" in cls  # the registry line exists

# ---------------------------------------------------------------------------
# embedding_dim is a live check (not dead data): a
# weights/recipe dim mismatch must fail loud, naming both sides.
# ---------------------------------------------------------------------------


class TestEmbeddingDimCheck:
    def test_dim_match_passes(self, provider, model_dir):
        """The recipe's embedding_dim equals the graph's output dim."""
        p = provider(RECIPE)
        img = (model_dir / "img.png").read_bytes()
        vecs = p.embed_images("tiny-embed", [img])
        assert len(vecs[0]) == 512

    def test_dim_mismatch_fails_loud_at_session_build(self, provider, model_dir):
        """A declared embedding_dim that disagrees with the .onnx file
        raises at first use (session build), naming both values."""
        import json as _json
        bad = _json.loads(RECIPE)
        bad["models"]["tiny-embed"]["io"]["output"]["embedding_dim"] = 768
        p = provider(_json.dumps(bad))
        img = (model_dir / "img.png").read_bytes()
        # Io-contract mismatch is a broken install.
        with pytest.raises(LLMKitConfigurationError, match="768"):
            p.embed_images("tiny-embed", [img])

    def test_no_dim_declared_no_check(self, provider, model_dir):
        """Entries without embedding_dim keep working (the field is
        optional); the runtime shape is still what the caller gets."""
        import json as _json
        nodim = _json.loads(RECIPE)
        del nodim["models"]["tiny-embed"]["io"]["output"]["embedding_dim"]
        p = provider(_json.dumps(nodim))
        img = (model_dir / "img.png").read_bytes()
        vecs = p.embed_images("tiny-embed", [img])
        assert len(vecs[0]) == 512


# ---------------------------------------------------------------------------
# path traversal (critical) + empty input list.
# Model ids are interpolated into filesystem paths; an absolute id or
# ``..`` must not escape model_dir. The escape check fires before any
# file lookup, so no real .onnx file is needed for the escape cases.
# ---------------------------------------------------------------------------


class TestPathTraversal:
    def test_dotdot_escape_rejected(self, provider, model_dir):
        p = provider(RECIPE)
        # A hostile id refuses at the data-only contract door
        # before any filesystem face is reached.
        with pytest.raises(LLMKitConfigurationError, match="no io contract"):
            p.embed_images("../../etc/passwd", [b"x"])

    def test_absolute_id_rejected(self, provider, model_dir):
        p = provider(RECIPE)
        # A hostile id refuses at the data-only contract door
        # before any filesystem face is reached.
        with pytest.raises(LLMKitConfigurationError, match="no io contract"):
            p.embed_images("/etc/passwd", [b"x"])

    def test_transcriber_dotdot_escape_rejected(self, provider, model_dir):
        recipe = json.dumps({"models": {
            "..": {
                "task": "transcription",
                "task_config": {"tokenizer": ".."},
            }
        }})
        p = provider(recipe)
        with pytest.raises(LLMKitRequestError, match="escapes model_dir"):
            p.transcribe("..", b"audio")

    def test_transcriber_absolute_escape_rejected(self, provider, model_dir):
        recipe = json.dumps({"models": {
            "/etc": {
                "task": "transcription",
                "task_config": {"tokenizer": "/etc"},
            }
        }})
        p = provider(recipe)
        with pytest.raises(LLMKitRequestError, match="escapes model_dir"):
            p.transcribe("/etc", b"audio")

    def test_transcriber_encoder_escape_rejected(self, provider, model_dir):
        # The encoder/decoder join was unguarded off model_root: a
        # malformed task_config encoder path must not escape
        # model_dir either (the model dir here is a valid id inside it).
        recipe = json.dumps({"models": {
            "tiny-ws": {
                "task": "transcription",
                "task_config": {
                    "encoder": "../../etc/passwd",
                    "decoder": "decoder.onnx",
                    "tokenizer": "tiny-ws",
                },
            }
        }})
        p = provider(recipe)
        with pytest.raises(LLMKitRequestError, match="escapes model_dir"):
            p.transcribe("tiny-ws", b"audio")

    def test_legit_model_id_still_works(self, provider, model_dir):
        """The check must not over-reach: a plain model id that maps
        to a file inside model_dir still resolves."""
        p = provider(RECIPE)
        img = (model_dir / "img.png").read_bytes()
        out = p.embed_images("tiny-embed", [img])
        assert len(out[0]) == 512


class TestEmptyImageList:
    def test_embed_images_empty_returns_empty(self, provider, model_dir):
        """np.stack([]) would raise; every other embed method in the
        codebase returns [] for empty input."""
        p = provider(RECIPE)
        assert p.embed_images("tiny-embed", []) == []


def test_io_contract_requires_the_run_time_names(provider, model_dir):
    # Load-time validation owns unknown names; this face owns
    # PRESENCE (non-embed entries legitimately omit transform/
    # postprocess, but an embed-pipeline entry without them fails
    # loud and typed, not KeyError downstream).
    p = provider(RECIPE)
    p._recipes["tiny-embed"]["io"]["input"].pop("transform")
    with pytest.raises(LLMKitConfigurationError, match="names no transform"):
        p._io_contract_for("tiny-embed")


def test_missing_bundled_recipe_file_fails_loud():
    """The bundled onnx_models.json is the package's own data: its
    absence is an install-integrity fault (same face as corruption),
    never the silent empty-recipes degrade. An explicit recipe
    override rides provider_configs -- the consumer hook."""
    from unittest.mock import patch

    p = OnnxProvider.__new__(OnnxProvider)
    with patch("builtins.open", side_effect=FileNotFoundError("gone")):
        with pytest.raises(LLMKitConfigurationError, match="missing"):
            p._load_recipes()
