"""JSON output robustness (a non-serializable ``resp.raw`` must not
crash --json mode), the guarded httpx import in the capability check,
one-pass model suggestion.
"""

from __future__ import annotations

import inspect
import json
import sys

import pytest

# LLMClient() construction in the M42 helpers relies on the mock
# env baseline (fail-closed validate(); conftest documents the
# load-bearing setenv baseline).
pytestmark = pytest.mark.usefixtures("_mock_env")


# --- M37: render_json_response must not crash on non-serializable raw ---


def test_render_json_response_non_serializable_raw_degrades_to_str():
    """A provider that stores a non-JSON-serializable object in
    resp.raw (bytes, a response object, a Pydantic model) must not
    crash --json mode with a TypeError. default=str degrades each
    such value to its str() representation."""
    from llmkit import ChatResponse
    from llmkit.cli_helpers.output import render_json_response

    resp = ChatResponse(
        text="hello",
        model="openai/gpt-5.2",
        provider="openai",
        raw={"payload": b"\x00\xff", "obj": object()},
    )
    out = render_json_response(resp)  # pre-M37: TypeError here
    payload = json.loads(out)
    assert payload["text"] == "hello"
    assert payload["raw"]["payload"] == str(b"\x00\xff")
    assert isinstance(payload["raw"]["obj"], str)


def test_render_json_response_plain_dict_unchanged():
    """A JSON-clean raw still renders byte-for-byte as before
    (default=str is only consulted for non-serializable values)."""
    from llmkit import ChatResponse
    from llmkit.cli_helpers.output import render_json_response

    resp = ChatResponse(
        text="hi",
        model="ollama/llama3.2",
        provider="ollama",
        raw={"choices": [{"text": "hi"}], "tokens": 3},
    )
    payload = json.loads(render_json_response(resp))
    assert payload["raw"] == {"choices": [{"text": "hi"}], "tokens": 3}


# --- M38: guarded httpx import in the capability check -------------


class _ClientRaising:
    """Fake client whose list_models_full raises the given error."""

    def __init__(self, exc: BaseException):
        self._exc = exc

    def list_models_full(self, *, provider):
        raise self._exc


def test_capability_check_httpx_import_failure_degrades_cleanly(monkeypatch):
    """If `import httpx` ever fails (partial env, vendored build
    without httpx), the capability check must not raise ImportError at
    the exact moment the caller is deciding whether to proceed -- it
    degrades to the other transport/auth exception types. Setting sys.modules["httpx"] = None makes any subsequent
    `import httpx` statement raise ImportError."""
    from llmkit.cli_helpers.capability import check_model_capability

    monkeypatch.setitem(sys.modules, "httpx", None)

    # Transport error (OSError covers httpx's connect/timeout family):
    # fail open, no ImportError.
    ok, reason = check_model_capability(
        "openai/gpt-5.2", "completion", _ClientRaising(OSError("dns boom"))
    )
    assert (ok, reason) == (True, "")

    # LLMKitError stays in the degraded tuple too.
    from llmkit.errors import LLMKitProviderError

    ok, reason = check_model_capability(
        "openai/gpt-5.2",
        "completion",
        _ClientRaising(LLMKitProviderError("openai", 503, "upstream unavailable")),
    )
    assert (ok, reason) == (True, "")

    # Programming errors still surface (the narrowing contract is
    # unchanged by the degradation).
    with pytest.raises(ValueError):
        check_model_capability(
            "openai/gpt-5.2", "completion", _ClientRaising(ValueError("bug"))
        )


def test_capability_check_httpx_import_guarded_inside_function():
    """Structural pin: the httpx import lives inside the check (so a
    failure is catchable), not at module top level where it would be
    an unguarded crash site at import time."""
    import llmkit.cli_helpers.capability as mod

    src = inspect.getsource(mod.check_model_capability)
    assert "import httpx" in src
    top_src = inspect.getsource(mod)
    # A top-level import would sit before the first `def ` in the
    # module body; the only occurrence must be inside the function.
    first_def = top_src.index("def ")
    assert top_src.count("import httpx") == 1
    assert "import httpx" not in top_src[:first_def]


# --- M42: single-pass model suggestion ------------------------------


def _model(id: str, caps: dict) -> "object":
    from llmkit.model_info import ModelInfo

    return ModelInfo(
        id=id, provider="openai", family="gpt",
        display_name=id, capabilities=caps,
    )


def _client_with(models):
    from llmkit import LLMClient

    class P:
        def list_models_full(self_inner):
            return list(models)

    client = LLMClient()
    client.swap_provider("openai", P())
    return client


def test_m42_embed_only_message_single_pass_form():
    """The consolidated suggestion message (embed-only model used for
    chat): tags the model, names the capability, suggests the
    chat-capable alternative."""
    from llmkit import COMPLETE_CAPABILITY
    from llmkit.cli_helpers.capability import check_model_capability

    client = _client_with([
        _model("text-embedding-3-small", {"embedding": True, "completion": False}),
        _model("gpt-4o-mini", {"completion": True}),
    ])
    ok, reason = check_model_capability(
        "openai/text-embedding-3-small", COMPLETE_CAPABILITY, client
    )
    assert ok is False
    assert "is embed-only" in reason
    assert "gpt-4o-mini" in reason
    assert "for chat" in reason


def test_m42_chat_only_message_single_pass_form():
    """Mirror case: chat-only model used for embed."""
    from llmkit import EMBED_CAPABILITY
    from llmkit.cli_helpers.capability import check_model_capability

    client = _client_with([
        _model("gpt-4o-mini", {"completion": True}),
        _model("text-embedding-3-small", {"embedding": True, "completion": False}),
    ])
    ok, reason = check_model_capability("openai/gpt-4o-mini", EMBED_CAPABILITY, client)
    assert ok is False
    assert "is chat-only" in reason
    assert "text-embedding-3-small" in reason
    assert "for embed" in reason


def test_m42_no_alternative_messages():
    """When no same-capability alternative exists, the message says so
    explicitly (previously these two branch-specific strings were the
    only ones covering this case)."""
    from llmkit import COMPLETE_CAPABILITY, EMBED_CAPABILITY
    from llmkit.cli_helpers.capability import check_model_capability

    chat_only_client = _client_with([
        _model("gpt-4o-mini", {"completion": True, "embedding": False}),
    ])
    ok, reason = check_model_capability("openai/gpt-4o-mini", EMBED_CAPABILITY, chat_only_client)
    assert ok is False
    assert "no embed-capable models" in reason

    embed_only_client = _client_with([
        _model("text-embedding-3-small", {"embedding": True, "completion": False}),
    ])
    ok, reason = check_model_capability(
        "openai/text-embedding-3-small", COMPLETE_CAPABILITY, embed_only_client
    )
    assert ok is False
    assert "no chat-capable models" in reason


def test_m42_single_suggestion_scan_structural_pin():
    """Structural pin (M42 + M37): the model list is traversed exactly
    once. The chat and embed branches each did a fresh next(...)
    scan on top of the match scan; the suggestion now folds into a
    dict-dispatched scan, and the match scan and the all_ids guard fold
    into the same pass -- one `for m in models` that collects (matched,
    alternative, all_ids). No separate next(...) scan over models
    remains."""
    import llmkit.cli_helpers.capability as mod

    src = inspect.getsource(mod.check_model_capability)
    # The dead per-branch structure is gone: the old code had one
    # `if capability == ...` branch per capability, each with its own
    # suggestion scan. M42 replaced that with a single dict-dispatched
    # scan; M37 removed the separate scan entirely.
    assert "if capability == COMPLETE_CAPABILITY" not in src
    assert "if capability == EMBED_CAPABILITY" not in src
    # No second scan over the model list: the only `for m in models`
    # in the function is the single-pass collector, and no `next(...)`
    # re-scans it for a suggestion.
    assert src.count("for m in models") == 1
    assert "next(\n        (m.id for m in models" not in src
