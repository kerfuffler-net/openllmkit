"""ProtocolProfile: the data that differs between OpenAI-wire providers.

The openai and vllm providers speak one wire. Everything that differs between them is
a field here, so the converter, option validator and SSE line processor are written
once and parameterized by a profile, never copied.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProtocolProfile:
    """One OpenAI-wire provider's deltas, as data."""

    provider_key: str  # data lookups, finish-reason table, error attribution
    label: str  # the name error strings use ("OpenAI", "vLLM")
    reasoning_spec: str  # spec cited in the non-reasoning-model refusal hint
    route_prefix: str = ""  # "<key>/" route prefix stripped before row lookups
    top_k_hint: str = ""  # appended to the unsupported-option error for top_k
    # extra sampling params the profile's wire accepts, forwarded
    # verbatim by the shared validator ([spec 112]: the vllm wire
    # takes top_k)
    extra_sampling_params: tuple[str, ...] = ()
    reasoning_fields: tuple[str, ...] = ()  # wire fields carrying reasoning text, precedence order


OPENAI_PROFILE = ProtocolProfile(
    provider_key="openai",
    label="OpenAI",
    reasoning_spec="spec 110",
    top_k_hint=(
        " Hint: OpenAI does not support top_k; "
        "use temperature and top_p instead. If you "
        "need top_k semantics, route through "
        "anthropic/<model> or ollama/<model>."
    ),
)

VLLM_PROFILE = ProtocolProfile(
    provider_key="vllm",
    label="vLLM",
    reasoning_spec="spec 112",
    route_prefix="vllm/",
    # server-parser-dependent spelling: the qwen3 engine parser emits ``reasoning``,
    # deepseek-style parsers emit ``reasoning_content``
    reasoning_fields=("reasoning", "reasoning_content"),
    # [spec 112]: the vllm chat wire accepts top_k natively (the
    # ChatCompletionRequest carries it in 0.32 and 0.35 alike); the
    # shared validator forwards it verbatim for this profile
    extra_sampling_params=("top_k",),
)
