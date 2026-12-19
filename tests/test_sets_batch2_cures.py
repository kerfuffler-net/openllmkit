"""Batch-2 pins: the eight mechanical error-face rows.

H7/H8: the gemini/ollama parse layers' valid-JSON-wrong-shape refusals ride
the plain LLMKitProviderError face -- LLMKitMalformedResponseError is the
retryable truncated-200 class; a well-typed 200 body with the wrong shape
is a provider fault, never a retry. H9/H10: the onnx runtime boundary maps
non-LLMKitError escapes onto the bare base and the modality gate reads the
io contract before the session build. H11: the whisper engine tuple
unpacks by name and a malformed tuple refuses typed. H15: the complete
loaders return (value, error), never print, and the caller emits the final
line verbatim. H17: the REPL send-gate sweeps only assistant turns with no
provider-acceptable content (tool-use turns survive). H22: the ollama
cloud structured-output gate rides the shared preflights.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from llmkit.errors import (
    LLMKitConfigurationError,
    LLMKitError,
    LLMKitMalformedResponseError,
    LLMKitNotSupportedError,
    LLMKitProviderError,
    LLMKitRequestError,
)
from llmkit.messages import ImageBlock, TextBlock, ToolUseBlock


_SCHEME = {"type": "object", "properties": {"a": {"type": "string"}}}


# --- H7/H8: the malformed-tax routing ---------------------------------------

def test_gemini_usage_count_shape_refuses_plain_provider_error():
    from llmkit.providers.gemini.parse import _typed_token_count
    for junk in ("5", [2], 2.0, True):
        with pytest.raises(LLMKitProviderError, match="usageMetadata"):
            _typed_token_count("gemini", junk, "promptTokenCount")
    with pytest.raises(LLMKitProviderError) as exc:
        _typed_token_count("gemini", "5", "promptTokenCount")
    assert not isinstance(exc.value, LLMKitMalformedResponseError)


def test_gemini_missing_candidates_refuses_plain_provider_error():
    from llmkit.providers.gemini.parse import _parse_response
    with pytest.raises(LLMKitProviderError, match="no candidates") as exc:
        _parse_response("gemini", "m", {})
    assert not isinstance(exc.value, LLMKitMalformedResponseError)


def test_gemini_embed_shape_refuses_plain_provider_error():
    from llmkit.providers.gemini.parse import _parse_embed_response
    with pytest.raises(LLMKitProviderError, match="no 'embeddings'") as exc:
        _parse_embed_response("gemini", "m", {})
    assert not isinstance(exc.value, LLMKitMalformedResponseError)


def test_gemini_listing_limit_shape_refuses_plain_provider_error():
    from llmkit.providers.gemini.models import translate_gemini_entry
    with pytest.raises(LLMKitProviderError, match="not an int") as exc:
        translate_gemini_entry(
            {"name": "models/m", "inputTokenLimit": "big"}, "gemini")
    assert not isinstance(exc.value, LLMKitMalformedResponseError)


def test_ollama_missing_message_refuses_plain_provider_error():
    from llmkit.providers.ollama.convert import _ollama_response_to_chat
    with pytest.raises(LLMKitProviderError, match="no message key") as exc:
        _ollama_response_to_chat("ollama", "llava", {"done": True})
    assert not isinstance(exc.value, LLMKitMalformedResponseError)
    with pytest.raises(LLMKitProviderError, match="wrong type for message"):
        _ollama_response_to_chat("ollama", "llava", {"message": "nope"})


# --- H9: the onnx runtime boundary ------------------------------------------

def test_onnx_embed_runtime_breakage_rides_llmkit_error(monkeypatch):
    from llmkit.providers.onnx import embed_io as embed_io_mod
    from llmkit.providers.onnx import provider as onnx_mod

    def _boom(img_bytes, params, np):
        raise RuntimeError("transform blew up")

    monkeypatch.setitem(embed_io_mod.TRANSFORMS, "burst_transform", _boom)
    p = onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)
    monkeypatch.setattr(p, "_session_for", lambda m: object())
    monkeypatch.setattr(
        p,
        "_io_contract_for",
        lambda m: {
            "input": {"modality": "image",
                      "transform": "burst_transform",
                      "tensor": {"name": "pixel_values"}},
            "output": {"postprocess": "unit_normalize", "select": 0},
        },
    )
    with pytest.raises(LLMKitError) as exc:
        p.embed_images("m", [b"\xff"])
    # The boundary maps the bare escape onto LLMKitError's base; the
    # typed faces (Configuration/Request) re-raise untouched, so a
    # boundary-mapped breakage carries neither.
    assert not isinstance(exc.value, (LLMKitConfigurationError,
                                      LLMKitRequestError))


# --- H10: the modality gate order -------------------------------------------

def test_onnx_wrong_modality_refuses_before_session(monkeypatch):
    from llmkit.providers.onnx import provider as onnx_mod

    def _no_session(m):
        raise AssertionError("_session_for must not run before the gate")

    p = onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)
    monkeypatch.setattr(p, "_io_contract_for",
                        lambda m: {"input": {"modality": "image",
                                             "tensor": {"name": "x"}},
                                   "output": {"postprocess": "unit_normalize",
                                              "select": 0}})
    monkeypatch.setattr(p, "_session_for", _no_session)
    with pytest.raises(LLMKitNotSupportedError, match="takes image input"):
        p.embed("m", ["hi"])


# --- H11: the whisper engine-tuple face -------------------------------------

def test_whisper_malformed_engine_tuple_refuses_typed(monkeypatch):
    from llmkit.providers.onnx import provider as onnx_mod

    class _Engine:
        def transcribe(self, audio, *, language=None):
            return "text", None  # wrong arity for the four-field contract

    p = onnx_mod.OnnxProvider.__new__(onnx_mod.OnnxProvider)
    monkeypatch.setattr(p, "_transcriber_for", lambda m: _Engine())
    with pytest.raises(LLMKitRequestError, match="malformed"):
        p.transcribe("m", b"\x00\x01")


# --- H15: the loader (value, error) convention ------------------------------

def test_complete_loaders_return_value_error_and_never_print(tmp_path, capsys):
    from llmkit.cli_helpers.complete import (
        load_complete_images,
        load_complete_system,
        load_format_schema,
    )

    schema, err = load_format_schema(str(tmp_path / "absent.json"))
    assert schema is None
    assert "cannot read format schema" in err
    assert capsys.readouterr().err == ""

    loaded, err = load_complete_system(SimpleNamespace(
        system=None, system_file=str(tmp_path / "absent.txt"),
        format_schema=None))
    assert loaded is None
    assert "cannot read system file" in err
    assert capsys.readouterr().err == ""

    blocks, err = load_complete_images(SimpleNamespace(images=[]))
    assert blocks == []
    assert err is None
    assert capsys.readouterr().err == ""


def test_loader_error_line_prints_at_the_calling_edge(capsys):
    # Byte parity: the caller prints the loader's final line
    # verbatim to stderr.
    from llmkit.cli_helpers.complete import load_format_schema
    _, err = load_format_schema("/nonexistent/nope.json")
    print(err, file=sys.stderr)
    assert "cannot read format schema" in capsys.readouterr().err


# --- H17: the REPL send-gate predicate ---------------------------------------

def test_repl_send_gate_keeps_tool_use_turns():
    from llmkit.cli_helpers.repl import _assistant_content_present
    # A tool-use assistant turn carries provider-acceptable content:
    # it survives the sweep.
    assert _assistant_content_present(
        [ToolUseBlock(id="c1", name="f", input={})]) is True
    assert _assistant_content_present("hello") is True
    assert _assistant_content_present([TextBlock(text="hi")]) is True
    # Empty faces still sweep.
    assert _assistant_content_present("") is False
    assert _assistant_content_present([TextBlock(text="")]) is False
    assert _assistant_content_present([ImageBlock(data=b"")]) is False


# --- H22: the gate rides the shared preflights -------------------------------

def test_ollama_cloud_gate_rides_the_preflights():
    import inspect
    from llmkit.providers.ollama.provider import OllamaProvider
    for name in ("_complete_preflight", "_stream_preflight"):
        gate = getattr(OllamaProvider, name)
        assert "run_gate" in inspect.signature(gate).parameters, name
        src = inspect.getsource(gate)
        assert "_check_cloud_structured_output(" in src, name


def test_preflight_gate_beats_the_payload_build():
    from llmkit.providers.ollama.provider import OllamaProvider
    p = OllamaProvider(base_url="http://127.0.0.1:9")
    try:
        # The gate fires before _preflight's empty-messages refusal:
        # a schema-bearing cloud request with NO messages still
        # refuses the structured-output face (the ordering pin).
        with pytest.raises(LLMKitNotSupportedError,
                           match="structured outputs"):
            p._stream_preflight(
                "glm-5.2:cloud", [],
                method="complete_stream", format_schema=_SCHEME,
                structured_output=None, options=None, tools=None,
                tool_choice=None, seed=None, stop=None, reasoning=None,
                output_cap=None, model_info=None,
            )
    finally:
        p.close()


def test_async_variants_keep_the_loop_safe_gate_preamble():
    import inspect
    from llmkit.providers.ollama.provider import OllamaProvider
    for name in ("acomplete", "acomplete_stream"):
        src = inspect.getsource(getattr(OllamaProvider, name))
        assert "await _acheck_cloud_structured_output(" in src, name
        assert "run_gate=False" in src, name
