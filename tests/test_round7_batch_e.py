"""Batch E red pins: audio size cap,
50 MB default, overridable by the caller."""
import pytest

import llmkit
from llmkit.client_config import ClientConfig
from llmkit.errors import LLMKitConfigurationError, LLMKitRequestTooLargeError


def _client(**kw):
    return llmkit.LLMClient(config=ClientConfig(
        default_provider="mock", default_model="mock/test", **kw))


def test_audio_cap_default_is_50_mb():
    assert ClientConfig(default_provider="mock",
                        default_model="mock/test").max_audio_bytes == 50 * 1024 * 1024


def test_oversize_audio_refused_before_provider_resolution():
    c = _client(max_audio_bytes=10)
    with pytest.raises(LLMKitRequestTooLargeError, match="audio"):
        c.transcribe(b"x" * 11, model="mock/x")


def test_oversize_audio_in_batch_names_the_index():
    c = _client(max_audio_bytes=10)
    with pytest.raises(LLMKitRequestTooLargeError, match=r"audio\[1\]"):
        c.transcribe([b"x" * 5, b"x" * 11], model="mock/x")


def test_audio_cap_overridable_by_kwarg():
    c = llmkit.LLMClient(config=ClientConfig(
        default_provider="mock", default_model="mock/test"),
        max_audio_bytes=10)
    with pytest.raises(LLMKitRequestTooLargeError, match="audio"):
        c.transcribe(b"x" * 11, model="mock/x")


# -- Medium 29 (CLI): the file is size-checked BEFORE it is read -------

def test_cli_transcribe_refuses_oversize_file_before_reading(tmp_path, capsys):
    from llmkit.cli import main
    big = tmp_path / "big.wav"
    with open(big, "wb") as f:
        f.truncate(50 * 1024 * 1024 + 1)   # sparse: no real 50 MB on disk
    # A model is required before the reads run: the oversize face rides
    # the read helper behind the model gate, so the call names its model.
    rc = main(["transcribe", str(big), "--transcribe-model", "onnx/whisper-tiny"])
    err = capsys.readouterr().err
    assert rc != 0
    assert "max_audio_bytes" in err


# -- High 14: message size cap (DP-E1 b): derived from the model's
# context window (4 bytes per token), overridable by the caller. ----

def test_message_cap_default_is_derived_not_fixed():
    assert ClientConfig(default_provider="mock",
                        default_model="mock/test").max_message_bytes is None


def test_message_cap_derived_from_context_window():
    from llmkit.client_engine import _message_cap
    from llmkit.model_info import get_lookup
    row = next(m for m in get_lookup("openai").iter_models()
               if m.context_window)
    assert _message_cap(None, row) == row.context_window * 4


def test_message_cap_unknown_window_means_no_cap():
    from llmkit.client_engine import _message_cap
    assert _message_cap(None, None) is None


def test_message_cap_override_wins():
    from llmkit.client_engine import _message_cap
    assert _message_cap(123, None) == 123


def test_oversize_message_refused_by_complete():
    from llmkit.messages import Message, Role
    c = _client(max_message_bytes=10)
    with pytest.raises(LLMKitRequestTooLargeError, match=r"messages\[0\]"):
        c.complete([Message(Role.USER, "x" * 11)])


def test_oversize_message_refused_by_stream():
    from llmkit.messages import Message, Role
    c = _client(max_message_bytes=10)
    with pytest.raises(LLMKitRequestTooLargeError, match=r"messages\[0\]"):
        c.complete_stream([Message(Role.USER, "x" * 11)])


def test_oversize_image_block_refused():
    from llmkit.messages import ImageBlock, Message, Role
    c = _client(max_message_bytes=10)
    with pytest.raises(LLMKitRequestTooLargeError, match=r"messages\[0\]"):
        c.complete([Message(Role.USER, [ImageBlock(data=b"x" * 11)])])


def test_message_cap_overridable_by_kwarg():
    from llmkit.messages import Message, Role
    c = llmkit.LLMClient(config=ClientConfig(
        default_provider="mock", default_model="mock/test"),
        max_message_bytes=10)
    with pytest.raises(LLMKitRequestTooLargeError, match=r"messages\[0\]"):
        c.complete([Message(Role.USER, "x" * 11)])


# -- Medium 39 (DP-E2 a): ConsumerModelData paths confined to a declared
# model_data_dir. Unset = unchanged behavior (no new restriction). ------

def _bundled_copy(dest):
    import shutil
    from pathlib import Path
    src = Path(llmkit.__file__).parent / "data" / "openai_models.json"
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "openai_models.json"
    shutil.copy(src, out)
    return out


def test_model_data_dir_default_is_none():
    assert ClientConfig(default_provider="mock",
                        default_model="mock/test").model_data_dir is None


def test_model_data_file_inside_dir_accepted(tmp_path):
    f = _bundled_copy(tmp_path / "ok")
    llmkit.LLMClient(config=ClientConfig(
        default_provider="mock", default_model="mock/test",
        model_data_files={"openai": [str(f)]},
        model_data_dir=str(tmp_path / "ok")))


def test_model_data_file_outside_dir_refused(tmp_path):
    f = _bundled_copy(tmp_path / "elsewhere")
    (tmp_path / "ok").mkdir()
    with pytest.raises(LLMKitConfigurationError, match="model_data_dir"):
        llmkit.LLMClient(config=ClientConfig(
            default_provider="mock", default_model="mock/test",
            model_data_files={"openai": [str(f)]},
            model_data_dir=str(tmp_path / "ok")))


def test_model_data_dotdot_escape_refused(tmp_path):
    _bundled_copy(tmp_path / "elsewhere")
    (tmp_path / "ok").mkdir()
    sneaky = tmp_path / "ok" / ".." / "elsewhere" / "openai_models.json"
    with pytest.raises(LLMKitConfigurationError, match="model_data_dir"):
        llmkit.LLMClient(config=ClientConfig(
            default_provider="mock", default_model="mock/test",
            model_data_files={"openai": [str(sneaky)]},
            model_data_dir=str(tmp_path / "ok")))


def test_model_data_symlink_escape_refused(tmp_path):
    f = _bundled_copy(tmp_path / "elsewhere")
    ok = tmp_path / "ok"
    ok.mkdir()
    link = ok / "link.json"
    link.symlink_to(f)
    with pytest.raises(LLMKitConfigurationError, match="model_data_dir"):
        llmkit.LLMClient(config=ClientConfig(
            default_provider="mock", default_model="mock/test",
            model_data_files={"openai": [str(link)]},
            model_data_dir=str(ok)))


def test_model_data_dir_overridable_by_kwarg(tmp_path):
    f = _bundled_copy(tmp_path / "elsewhere")
    (tmp_path / "ok").mkdir()
    with pytest.raises(LLMKitConfigurationError, match="model_data_dir"):
        llmkit.LLMClient(config=ClientConfig(
            default_provider="mock", default_model="mock/test",
            model_data_files={"openai": [str(f)]}),
            model_data_dir=str(tmp_path / "ok"))
