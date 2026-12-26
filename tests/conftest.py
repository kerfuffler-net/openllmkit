"""pytest config / shared fixtures."""

import pytest

from llmkit import ClientConfig
from llmkit.providers.mock import MockLLMProvider


@pytest.fixture(autouse=True)
def _isolated_learner():
    """The learner is process-wide state (llmkit.learning); every test starts and ends clean and enabled."""
    from llmkit.density import reset_learning, set_learning

    reset_learning()
    set_learning(True)
    yield
    reset_learning()
    set_learning(True)


@pytest.fixture(autouse=True)
def _pristine_llmkit_logger():
    """Every test ends with the package logger in the library's
    delivered state: NOTSET, root-inheriting, and no stderr handler
    of the library's own.

    The CLI entry's configure_logging() attaches one and sets an
    explicit level; this teardown removes exactly those (handlers a
    consumer attached independently survive -- the library never
    owns those) and hands the logger back the way the library
    delivers it.
    """
    import logging

    from llmkit.diagnostics import _LLMKitStderrHandler

    logger = logging.getLogger("llmkit")
    yield
    logger.handlers[:] = [
        h for h in logger.handlers
        if not isinstance(h, _LLMKitStderrHandler)
    ]
    logger.level = logging.NOTSET
    logger.propagate = True


@pytest.fixture
def _mock_env(monkeypatch):
    """Fail-closed config: set LLMKIT_PROVIDER / LLMKIT_MODEL
    to mock for each test so the existing test suite (which relies
    on the implicit mock default) continues to work. Individual
    tests that need a different provider override these with
    monkeypatch.

    The fixture is function-scoped:
    Session-scoped env mutation is brittle: a test that wants a
    different env would have to add its own cleanup fixture, and
    the global state was shared across the whole suite. Per-test
    setup via pytest's ``monkeypatch`` is automatic and isolated;
    no fixture ordering risk, no leaked state between cases.

    ``ClientMixin.__init__`` reads env vars via
    the post-validation fallback (the backward-compat safety
    net for callers that previously constructed
    ``LLMClient()`` with env vars set). The ``ClientConfig``
    dataclass ``__init__`` is now pure-explicit (no env reads)
    and the recommended env-driven entry point is
    ``ClientConfig.from_env()``. This fixture therefore does
    not affect the common pattern of
    ``LLMClient(default_provider="mock")`` -- that path is
    pure-explicit and never touches the environment.
    The fixture is not autouse: test files
    that rely on the env-var baseline declare it explicitly via
    ``pytestmark = pytest.mark.usefixtures("_mock_env")``. Tests
    that test the ``from_env()`` contract or fail-closed behaviour
    with the env unset simply don't request it (or delenv from a
    known baseline as before). Most tests don't care either way.

    Considered flipping to ``delenv`` to align
    the baseline with the fail-closed intent, but doing
    so broke 163 tests that relied on the no-args ``LLMClient()``
    / ``AsyncLLMClient()`` construction path (the post-validation
    fallback). The setenv baseline is therefore load-bearing
    for the existing test suite; flipping it is a much larger
    migration that belongs in its own release. The smaller
    cleanup here is to keep the setenv baseline but document
    the load-bearing role explicitly.
    """
    monkeypatch.setenv("LLMKIT_PROVIDER", "mock")
    monkeypatch.setenv("LLMKIT_MODEL", "mock/helmsman")
    monkeypatch.setenv("LLMKIT_EMBED_MODEL", "mock/compass")
    # Provider-endpoint hermeticity (extends the "keys
    # unset" gate contract to endpoints). An ambient OLLAMA_BASE_URL /
    # OLLAMA_HOST (e.g., the operator's box exporting its home Ollama
    # server) otherwise leaks into every client built from ambient env
    # and points requests past the respx localhost:11434 mocks. Tests
    # that need a specific endpoint set it explicitly, as before.
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)


@pytest.fixture
def mock_config():
    """A ClientConfig wired to the mock provider.

    Replaces the implicit "env vars set up the mock default"
    pattern. Tests that
    need a fully-configured mock default pass this fixture as
    the ``config=`` argument to ``LLMClient`` /
    ``AsyncLLMClient``.
    """
    return ClientConfig(
        default_provider="mock",
        default_model="mock/helmsman",
        default_embed_model="mock/compass",
    )


@pytest.fixture
def mock_provider():
    """A default MockLLMProvider for unit tests."""
    return MockLLMProvider()


@pytest.fixture
def canned_text():
    """Pre-canned chat response text."""
    return "this is a canned response"


@pytest.fixture
def client_with_mock(mock_provider):
    """LLMClient wired to a single mock provider for both prefixes."""
    from llmkit import LLMClient

    client = LLMClient(
        default_provider="ollama",
        default_model="ollama/llava",
        default_embed_model="ollama/nomic-embed-text",
    )
    client.swap_provider("ollama", mock_provider)
    client.swap_provider("anthropic", mock_provider)
    return client


# ---------------------------------------------------------------------------
# ONNX golden tests: default the model dir to the canonical cache location
# when it is present. The golden tests (test_onnx_whisper_golden) skip by
# design without LLMKIT_ONNX_MODEL_DIR -- the model files are optional --
# but when the canonical download location (~/.cache/llmkit/onnx,
# the documented default for scripts/download-piper-voice.sh-era tooling
# and the HuggingFace snapshot layout) actually holds whisper-tiny,
# the goldens should RUN, not skip.
# ---------------------------------------------------------------------------

def _default_onnx_model_dir() -> None:
    import os
    from pathlib import Path

    if os.environ.get("LLMKIT_ONNX_MODEL_DIR"):
        return  # explicit setting wins; never override the caller
    canonical = Path.home() / ".cache" / "llmkit" / "onnx"
    if (canonical / "whisper-tiny").is_dir():
        os.environ["LLMKIT_ONNX_MODEL_DIR"] = str(canonical)


_default_onnx_model_dir()


@pytest.fixture(autouse=True)
def _hermetic_provider_env(request, monkeypatch):
    """Non-live tests never inherit live *_BASE_URL env vars; the
    live-marker directory is exempt and sees the inherited env
    (exempted by the ``'live' in request.node.path.parts`` check
    below).

    A cleartext http BASE_URL from the live environment plus a test
    API key trips the cleartext refusal in constructions that
    never asked for that URL. Providers resolve their documented
    defaults (or an explicit base_url) in every test.
    """
    # The live-marker directory opts back in: its fixtures skip
    # (never fail) on an unreachable provider and read these same
    # vars at construction.
    if "live" in request.node.path.parts:
        return

    for var in (
        "OPENAI_BASE_URL",
        "ANTHROPIC_BASE_URL",
        "GEMINI_BASE_URL",
        "OLLAMA_BASE_URL",
        "VLLM_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)
