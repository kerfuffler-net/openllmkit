"""The provider capability contract: the declaration object and the
reader every provider, the client, and the registry consult. One home;
a new knob later is one new field with a default (not a breaking
change).

Vocabulary layout (one home per string):
- caps-dict keys: model_info_parse.CAPABILITY_FIELDS (canonical);
- the CLI task-door strings + the provider-ABC error-face names:
  llmkit.constants (its map names the shadowed rows);
- resolve_model's model-axis strings ("transcribe"/"speak" et al):
  resolve_model's own docstring contract -- CLI-layer vocabulary,
  deliberately outside the public root (which is pinned slim).
ProviderCapabilities owns the declaration FLAG names and defaults.
"""
from dataclasses import dataclass, fields
from typing import Any

from llmkit.errors import LLMKitConfigurationError


@dataclass(frozen=True)
class ProviderCapabilities:
    """What a provider declares it supports. Everything defaults to off (conservative).

    reasoning: accepts the per-call ``reasoning`` / ``include_reasoning`` knobs.
    structured_output_override: accepts the per-call ``structured_output`` override.
    trusts_unknown_models: ``check_model_capability`` trusts unknown model names instead of
        failing fast (a test utility's setting; real providers must not set it).
    stub: a registered-but-unimplemented placeholder that fails at call time.
    api_capabilities_exhaustive: merge mode B -- the live API's capability
        set is authoritative AND complete; the ladder fills no gaps.
    supports_embed_input_type: embed/aembed accept input_type
        ("query"/"document").
    supports_model_info_fetch: the API can report one model's metadata
        on demand (the resolution ladder's live step).
    A new knob later is one new field with a default (not a breaking change).
    """

    reasoning: bool = False
    structured_output_override: bool = False
    trusts_unknown_models: bool = False
    stub: bool = False
    api_capabilities_exhaustive: bool = False
    supports_embed_input_type: bool = False
    supports_model_info_fetch: bool = False
    # (specs 040/103/112) the provider
    # implements a CACHED list_models_full() -- the ladder's live-list
    # source. One new field with a default (not a breaking change).
    supports_model_list: bool = False
    # the transport can RETURN reasoning text
    # (anthropic/gemini: yes; openai chat completions: no --
    # openai-responses rides the Responses wire, which returns it).
    # include_reasoning=True on a False provider DEGRADES
    # honestly (the effort rides; the response names it),
    # never refuses
    reasoning_text: bool = False

    def __post_init__(self) -> None:
        """Every declared flag must be a bool (bool is an int subclass:
        an isinstance(int) check alone would admit 1).

        The declaration is the contract the client and the ladder read
        field-by-field; a truthy non-bool rides every check as True
        until one touches its identity. Refuse typed at construction,
        beside the other wire-boundary faces. The loop walks fields(),
        so the module's one-new-field law covers new knobs
        automatically.
        """
        for f in fields(self):
            val = getattr(self, f.name)
            if not isinstance(val, bool):
                raise LLMKitConfigurationError(
                    f"ProviderCapabilities.{f.name} must be bool, got "
                    f"{type(val).__name__}"
                )


def capabilities_of(provider: Any) -> ProviderCapabilities:
    """The provider's declaration (an instance or a class), or the conservative default.

    A bare double with no ``capabilities`` attribute reads as
    everything-off; a declaration of the WRONG SHAPE (a dict, a
    foreign class) raises :class:`LLMKitConfigurationError`, so a
    mistyped declaration never degrades silently to everything-off.
    """
    declared = getattr(provider, "capabilities", None)
    if declared is None:
        return ProviderCapabilities()
    if not isinstance(declared, ProviderCapabilities):
        raise LLMKitConfigurationError(
            f"provider {type(provider).__name__} declares "
            f"capabilities as {type(declared).__name__}; "
            "expected a ProviderCapabilities"
        )
    return declared
