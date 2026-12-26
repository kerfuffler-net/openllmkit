"""ClientConfig: construction-time configuration for LLMClient /
AsyncLLMClient.

Holds the config dataclass and the env-var default helper.
The retry-policy constants (``_NON_RETRYABLE``, ``_jitter_rng``)
live in ``llmkit.retry`` (they are consumed exclusively by the
retry machinery, not by config construction).
The router itself (``ClientMixin`` / ``LLMClient`` /
``AsyncLLMClient``) stays in ``llmkit.client`` and imports from here.
"""

from __future__ import annotations

from typing import Any

import os
import math
from dataclasses import dataclass, field

from llmkit.errors import (
    LLMKitConfigurationError,
)
from llmkit.constants import (
    DEFAULT_MAX_AUDIO_BYTES,
    DEFAULT_MAX_STREAM_TEXT,
    LLMKIT_EMBED_MODEL,
    LLMKIT_SPEAK_MODEL,
    LLMKIT_TRANSCRIBE_MODEL,
    LLMKIT_MODEL,
    LLMKIT_PROVIDER,
)

@dataclass
class ClientConfig:
    """Configuration for LLMClient and AsyncLLMClient.

    Pass to ``LLMClient(config=ClientConfig(...))`` or set individual
    fields. The library refuses a silent mock-provider default
    (fail-closed). Library consumers must
    pass an explicit provider/model or set the LLMKIT_PROVIDER /
    LLMKIT_MODEL env vars; the llmkit CLI passes mock explicitly as
    its default (a conscious CLI choice, not a library default).
    """
    # Fail-closed. No implicit mock default -- see validate().
    default_provider: str | None = None
    default_model: str | None = None
    default_embed_model: str | None = None
    default_transcribe_model: str | None = None
    default_speak_model: str | None = None
    provider_configs: dict[str, dict[str, Any]] = field(default_factory=dict)
    cost_tracking: bool = True
    pricing: dict[str, Any] | None = None
    default_retries: int = 3
    retry_budget: float = 30.0
    retry_backoff: float = 0.5
    # Consumer-provided model-data JSON files -- same bundled-file schema (version-checked,
    # format, strict-validated, gap-fill only. Either a list of paths
    # (all paths ride under the DEFAULT provider's key at lookup
    # time) or a {provider_key: [paths]} mapping matching the
    # implementation (_load_consumer_data in llmkit.client.base). None = no consumer data (the historical default).
    model_data_files: dict[str, list[str]] | list[str] | None = None
    # Per-item audio size cap for transcribe, overridable by the caller.
    max_audio_bytes: int = DEFAULT_MAX_AUDIO_BYTES
    # Per-message byte cap. None = derive from the model context window
    # (BYTES_PER_TOKEN bytes per token); an int overrides.
    max_message_bytes: int | None = None
    # Per-call aggregate streamed-text cap (chars). None = unbounded.
    max_stream_text: int | None = DEFAULT_MAX_STREAM_TEXT
    # The client seam re-runs the transport guard over every BUILT
    # provider (both build doors). False opts out.
    enforce_transport_audit: bool = True
    # When set, every model_data_files path must resolve (symlinks
    # and ".." followed) inside this directory.
    model_data_dir: str | None = None
    # Consumer-data containment default: an absolute model_data_files
    # path refuses without model_data_dir (a config-supplied absolute
    # path is an arbitrary file read). False opts out of that refusal.
    # The knob governs the no-root face only: a declared model_data_dir
    # confines every path regardless. Relative paths stay the
    # consumer's CWD-relative configuration -- not confined (a ".."
    # component reads outside the CWD).
    confine_model_data: bool = True

    def validate(self) -> None:
        """Validate the config's own values: the retry parameters, the
        size caps, and the option-shape law (``provider_configs``
        entries are dicts whose ``type`` is a string or None, the
        ``pricing`` table is a dict, the audit knob is a bool) --
        fail-loud at construction.

        A config with no default provider or model is legal: a client may route
        every call explicitly with ``model="provider/model"``. Nothing fails
        open -- a call that names no model and finds no default raises
        :class:`LLMKitConfigurationError` at call time (``_resolve``).
        """
        # Retry parameters: a negative retries / retry_budget / retry_backoff
        # silently disables (or makes meaningless) the retry behaviour in a
        # surprising way (e.g. retries=-1 -> no retries at all, with no error).
        # Fail loud at construction instead. ``None`` is a legitimate value:
        # it means "use the default" and is normalized later, so it is not
        # rejected here.
        # bool is an int subclass in Python -- reject it explicitly
        # (True < 0 is False, so a bare bool would silently ride the
        # value checks as the no-retry face); garbage strings refuse
        # typed; default_retries is a whole number (2.5 attempts is
        # not a count) while budget/backoff read a float fine.
        for _fname in ("default_retries", "retry_budget", "retry_backoff"):
            _val = getattr(self, _fname)
            if _val is not None and (
                isinstance(_val, bool) or not isinstance(_val, (int, float))
            ):
                raise LLMKitConfigurationError(
                    f"{_fname} must be a number or None, got {_val!r}"
                )
            if (
                _fname == "default_retries"
                and _val is not None
                and isinstance(_val, float)
            ):
                raise LLMKitConfigurationError(
                    f"default_retries must be a whole number, got {_val!r}"
                )
            if _val is not None and not math.isfinite(_val):
                raise LLMKitConfigurationError(
                    f"{_fname} must be a finite number, got {_val!r}"
                )
            if _val is not None and _val < 0:
                raise LLMKitConfigurationError(
                    f"{_fname} must be >= 0, got {_val}"
                )
        # The size caps are hard limits. A non-positive cap rejects every non-empty
        # input, and None / a non-int breaks the len() comparison with a TypeError at call time.
        # max_message_bytes may be None (derive the cap from the model's context window).
        # max_stream_text may be None (unbounded aggregate stream text).
        for _fname, _nullable in (
            ("max_audio_bytes", False), ("max_message_bytes", True),
            ("max_stream_text", True),
        ):
            _val = getattr(self, _fname)
            if _val is None and _nullable:
                continue
            if isinstance(_val, bool) or not isinstance(_val, int) or _val < 1:
                raise LLMKitConfigurationError(
                    f"{_fname} must be a positive integer"
                    f"{' or None' if _nullable else ''}, got {_val!r}"
                )
        # provider_configs values are per-provider config dicts: a
        # non-dict value (e.g. an int) refuses here with the typed
        # error (the client constructor's merge elif enforces the
        # same shape). The "type" field itself stays a BUILD-door
        # check (get_provider refuses it there, fail closed): a config
        # may legally store an entry it never builds (the
        # test_config_sets_provider_configs shape -- construction is
        # pure; only building an entry requires its type).
        if self.provider_configs is not None:
            if not isinstance(self.provider_configs, dict):
                raise LLMKitConfigurationError(
                    f"provider_configs must be a dict, got "
                    f"{type(self.provider_configs).__name__}"
                )
            for _pk, _pv in self.provider_configs.items():
                if not isinstance(_pv, dict):
                    raise LLMKitConfigurationError(
                        f"provider_configs[{_pk!r}] must be a dict, got "
                        f"{type(_pv).__name__}"
                    )
                _ptype = _pv.get("type")
                if _ptype is not None and (
                    isinstance(_ptype, bool) or not isinstance(_ptype, str)
                ):
                    raise LLMKitConfigurationError(
                        f"provider_configs[{_pk!r}]['type'] must be a "
                        f"string provider type or None; got {_ptype!r}"
                    )
        if self.pricing is not None and not isinstance(self.pricing, dict):
            raise LLMKitConfigurationError(
                f"pricing must be a dict of model name -> (input, output) "
                f"per-token tuples; got {type(self.pricing).__name__}"
            )
        if not isinstance(self.enforce_transport_audit, bool):
            raise LLMKitConfigurationError(
                f"enforce_transport_audit must be a bool, got "
                f"{self.enforce_transport_audit!r}"
            )
        if not isinstance(self.confine_model_data, bool):
            raise LLMKitConfigurationError(
                f"confine_model_data must be a bool, got "
                f"{self.confine_model_data!r}"
            )

    @classmethod
    def from_env(cls) -> "ClientConfig":
        """Build a :class:`ClientConfig` with defaults resolved from ``LLMKIT_*`` env vars.

        The dataclass ``__init__`` is pure: it accepts explicit args
        only and never reads ``os.environ``. Tests or scripts that
        want env-driven defaults construct via this classmethod
        instead. The behaviour split:

        - ``ClientConfig(default_provider="anthropic", default_model="...")`` -- no
          env reads at any point (test-friendly).
        - ``ClientConfig.from_env()`` -- reads ``LLMKIT_PROVIDER`` /
          ``LLMKIT_MODEL`` / ``LLMKIT_EMBED_MODEL`` /
          ``LLMKIT_TRANSCRIBE_MODEL`` / ``LLMKIT_SPEAK_MODEL`` and
          applies the values as defaults. Missing env vars are silently ``None``
          (same as not passing the kwarg).

        The env fallback in ``ClientMixin.__init__`` fires AFTER
        ``validate()`` has accepted the config (the post-validation
        fallback that fills any remaining ``None`` in
        ``cfg.default_*``), while the dataclass ``__init__`` itself
        is pure-explicit. This classmethod is the recommended
        entry point for env-driven defaults. The post-validation
        fallback in ``__init__`` is the required mechanism that
        lets a bare ``LLMClient()`` (or any config with unset
        ``default_*`` fields) pick up env vars at call time --
        the fail-closed path depends on it, so it is documented
        behavior, not a compatibility net.

        ``LLMClient(ClientConfig.from_env())`` remains the
        explicit, testable form for callers that want visible
        env-driven defaults.
        """
        env_provider, env_model, env_embed, env_transcribe, env_speak = _env_defaults()
        return cls(
            default_provider=env_provider,
            default_model=env_model,
            default_embed_model=env_embed,
            default_transcribe_model=env_transcribe,
            default_speak_model=env_speak,
        )



def _env_defaults() -> tuple[str | None, str | None, str | None, str | None, str | None]:
    """Read the five ``LLMKIT_*`` env vars exactly once.

    Single source of truth for env-var resolution. Every site that
    needs env defaults -- ``ClientConfig.from_env()`` and the
    ``ClientMixin.__init__`` post-validation fallback -- calls this
    helper, guaranteeing the reads agree within a single
    construction cycle.

    Returns ``(provider, model, embed_model, transcribe_model, speak_model)``
    -- each ``None`` when the corresponding env var is unset or empty.
    """
    return (
        os.getenv(LLMKIT_PROVIDER) or None,
        os.getenv(LLMKIT_MODEL) or None,
        os.getenv(LLMKIT_EMBED_MODEL) or None,
        os.getenv(LLMKIT_TRANSCRIBE_MODEL) or None,
        os.getenv(LLMKIT_SPEAK_MODEL) or None,
    )


__all__ = ["ClientConfig"]


