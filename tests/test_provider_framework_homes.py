"""Enforcement pins for the provider framework's one-per-law homes.

Two laws are single-homed by design; these pins make the single home
gate-owned, so a provider regrowing its own law copy trips the suite,
not the next review:

- kwargs validation (spec 094): ``LLMProvider._reject_unknown_kwargs``
  is the one home; every shipped provider routes its ``**_unused``
  check through it, none re-spells the law. OnnxProvider keeps the
  spec'd deviation (its own message shape, same fail-closed contract).
- retry classification (spec 091): ``llmkit.retry`` owns the retryable
  taxonomy; no provider module names its own.
"""

from __future__ import annotations

import inspect
import pathlib

import pytest

from llmkit.providers.anthropic.provider import AnthropicProvider
from llmkit.providers.gemini import GeminiProvider
from llmkit.providers.mock.provider import MockLLMProvider
from llmkit.providers.ollama.provider import OllamaProvider
from llmkit.providers.onnx.provider import OnnxProvider
from llmkit.providers.openai.provider import OpenAIProvider
from llmkit.providers.openai_responses.provider import OpenAIResponsesProvider
from llmkit.providers.vllm.provider import VllmProvider

KWARG_CALLERS = (
    OpenAIProvider,
    AnthropicProvider,
    OllamaProvider,
    GeminiProvider,
    MockLLMProvider,
    VllmProvider,
    OpenAIResponsesProvider,
)


@pytest.mark.parametrize("cls", KWARG_CALLERS, ids=lambda c: c.__name__)
def test_kwargs_validation_routes_through_the_one_home(cls):
    src = inspect.getsource(cls.__init__)
    assert "self._reject_unknown_kwargs(" in src, (
        f"{cls.__name__} stopped routing kwargs validation through the "
        f"one home (LLMProvider._reject_unknown_kwargs) -- spec 094's "
        f"law regrew as a per-provider copy"
    )
    assert "if _unused:" not in src, (
        f"{cls.__name__} re-spells the kwargs law inline; the one home "
        f"owns the raise (spec 094)"
    )


def test_onnx_kwargs_keeps_its_specd_deviation():
    """OnnxProvider's own message shape (names the accepted set) is the
    documented deviation, not a law copy to normalize."""
    src = inspect.getsource(OnnxProvider.__init__)
    assert "got unknown kwargs" in src


def test_the_kwargs_home_lives_on_the_base():
    from llmkit.provider import LLMProvider

    helper = inspect.getsource(LLMProvider._reject_unknown_kwargs)
    assert "TypeError" in helper
    assert "got unexpected keyword argument(s): " in helper, (
        "the byte-stable message face (spec 094) left the one home"
    )
    assert "', '.join(sorted(unused))" in helper


def test_the_transport_guard_applies_at_the_allocation_seam():
    """The credentialed-call transport law applies where every wire
    provider's __init__ lands: _init_client owns the application --
    the refusal rides BEFORE the client allocation -- and no provider
    module references the guard directly (the seam and the guard's
    one home are its only two faces)."""
    from llmkit.provider import LLMProvider

    seam = inspect.getsource(LLMProvider._init_client)
    assert "_refuse_cleartext(" in seam, (
        "the allocation seam stopped owning the transport law's "
        "application -- a wire provider can now forget the refusal"
    )
    assert seam.index("_refuse_cleartext(") < seam.index(
        "self._transport.init_client"
    ), (
        "the transport-law refusal must precede the client allocation "
        "-- validate-then-allocate holds at the seam"
    )
    root = pathlib.Path(__file__).resolve().parent.parent / "src" / "llmkit" / "providers"
    for path in sorted(root.rglob("*.py")):
        src = path.read_text(encoding="utf-8")
        assert "_refuse_cleartext" not in src, (
            f"{path.relative_to(root.parent.parent)}: a hand-rolled "
            f"transport-guard face re-applies the law; the base seam "
            f"(LLMProvider._init_client) owns the application"
        )


@pytest.mark.parametrize(
    "cls",
    (AnthropicProvider, OpenAIProvider, OllamaProvider, GeminiProvider,
     VllmProvider, OpenAIResponsesProvider),
    ids=lambda c: c.__name__,
)
def test_every_wire_provider_reaches_the_guard_seam(cls):
    """The seam is only as universal as the reach: the four ctor-owning
    wire providers must still call _init_client; the subclasses must
    inherit the OpenAI ctor verbatim (no re-shape that skips it)."""
    from llmkit.providers.openai.provider import OpenAIProvider as _OpenAI

    direct = (AnthropicProvider, OpenAIProvider, OllamaProvider, GeminiProvider)
    if cls in direct:
        assert "_init_client(" in inspect.getsource(cls.__init__), (
            f"{cls.__name__} no longer reaches the allocation seam; the "
            f"transport-law refusal now has a bypass"
        )
    else:
        reach_src = inspect.getsource(cls.__init__)
        assert "super().__init__(" in reach_src, (
            f"{cls.__name__} rides the ctor chain no longer; the "
            f"transport-law refusal now has a bypass"
        )
        if cls is OpenAIResponsesProvider:
            assert cls.__init__ is _OpenAI.__init__, (
                f"{cls.__name__} re-shaped its ctor; the inherited seam "
                f"reach needs re-pinning against the new shape"
            )


def test_retry_taxonomy_is_single_homed():
    """The taxonomy's one home exists (llmkit.retry, positive anchor);
    no other module -- provider or core -- owns a retryable decision
    or a status set under any spelling."""
    root = pathlib.Path(__file__).resolve().parent.parent / "src" / "llmkit"
    retry_src = (root / "retry.py").read_text(encoding="utf-8")
    assert "def _is_retryable" in retry_src, (
        "the one home (llmkit.retry, spec 091) lost the classifier itself"
    )
    assert "_NON_RETRYABLE = (" in retry_src
    offenders = []
    for path in sorted(root.rglob("*.py")):
        if path.name == "retry.py":
            continue
        src = path.read_text(encoding="utf-8")
        hits = [
            token
            for token in (
                "def _is_retryable", "def is_retryable",
                "_RETRYABLE = ", "_NON_RETRYABLE = ",
            )
            if token in src
        ]
        if hits:
            offenders.append(f"{path.relative_to(root)}: {hits}")
    assert offenders == [], (
        f"retry classification regrew outside the one home "
        f"(llmkit.retry, spec 091): {offenders}"
    )


def test_the_kwargs_message_is_byte_stable():
    """The kwargs home's headline promise, pinned rendered: class name
    + sorted keys, byte-identical to the documented face (spec 094)."""
    from llmkit.provider import LLMProvider

    class _Probe:
        """A stand-in self: the helper reads nothing but the class name."""

    probe = _Probe()

    with pytest.raises(TypeError) as exc:
        LLMProvider._reject_unknown_kwargs(probe, {"org", "api_key", "zzz"})
    assert str(exc.value) == (
        "_Probe got unexpected keyword argument(s): api_key, org, zzz"
    )
