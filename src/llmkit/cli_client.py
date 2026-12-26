"""CLI client construction shared by every subcommand: provider/model resolution (flag, then env), the provider_configs table, the tracked client builder with its atexit cleanup stack, and the capability-check ritual. Imports ``cli_parser`` (PROVIDER_FLAGS), ``cli_options``
(ProviderOptions), and ``cli_helpers.capability`` from the CLI layer;
the CLI command modules import this one.
"""

from __future__ import annotations

from typing import Any, Callable
import atexit
import contextlib
import os
import sys
import threading

from llmkit import (
    LLMClient,
    LLMKIT_EMBED_MODEL,
    LLMKIT_SPEAK_MODEL,
    LLMKIT_TRANSCRIBE_MODEL,
    LLMKIT_MODEL,
    LLMKIT_PROVIDER,
    LLMKitConfigurationError,
)
from llmkit.cli_helpers.capability import check_model_capability
from llmkit.cli_options import ProviderOptions
from llmkit.cli_parser import PROVIDER_FLAGS


# The CLI's conscious provider default (the build's note + the info
# face's listing read it; never injected into model defaults).
DEFAULT_PROVIDER = "mock"


# ---------------------------------------------------------------------------
# Provider / model configuration shared across subcommands
# ---------------------------------------------------------------------------

# The provider-override flags are defined ONCE, in cli_parser
# (PROVIDER_FLAGS -- the table add_provider_flags defines the argparse
# flags from, and this module resolves provider_configs from). Adding
# a provider is a one-row edit there.


def _provider_configs(opts: ProviderOptions) -> dict[str, dict[str, Any]]:
    """Table-driven provider_configs builder.

    Every entry carries its explicit "type" (the library requires it).
    --stream-timeout applies to every real provider entry; the mock
    default is unaffected.
    """
    provider_configs: dict[str, dict[str, Any]] = {}
    for flag, _cli_flag, prov, key, _help in PROVIDER_FLAGS:
        value = getattr(opts, flag)
        if value:
            provider_configs.setdefault(prov, {"type": prov})[key] = value
    if opts.stream_timeout is not None:
        # The provider set is the PROVIDER_FLAGS table (the CLI's one provider source), never a
        # registry walk: parsing arguments must not trigger provider imports.
        for _key in sorted({row[2] for row in PROVIDER_FLAGS}):
            provider_configs.setdefault(_key, {"type": _key})["stream_timeout"] = opts.stream_timeout
    return provider_configs


def _build_client(opts: ProviderOptions) -> LLMClient:
    """Construct an LLMClient from the parsed CLI args.

    The provider-specific overrides (Ollama base URL, Anthropic key,
    OpenAI key, etc.) are read from flags first, then env. We pass
    them through the ``provider_configs`` constructor arg, which
    the LLMClient uses to construct providers lazily on first call.
    """
    # Warn if defaulting to mock provider without explicit config. The
    # warning covers the chat, embed, AND transcribe models -- any
    # explicitly-resolved model suppresses the note. Every axis resolves
    # through the shared resolvers (resolve_provider / resolve_model)
    # -- the same flag-or-env chain the other subcommands use.
    _provider = resolve_provider(opts)
    _chat_model = resolve_model(opts, capability="complete")
    _embed_model = resolve_model(opts, capability="embed")
    # transcribe names its own model; a transcription run never touches
    # the chat provider, so it suppresses the note too.
    _transcribe_model = resolve_model(opts, capability="transcribe")
    # speak names its own model: a synthesis run never touches the
    # chat provider either.
    _speak_model = resolve_model(opts, capability="speak")
    if (_provider is None and not _chat_model and not _embed_model
            and not _transcribe_model and not _speak_model):
        print(
            "Note: using mock provider (no LLMKIT_PROVIDER set). "
            "Set LLMKIT_PROVIDER or pass --model to use a real provider.",
            file=sys.stderr,
        )
    provider_configs = _provider_configs(opts)
    # The library refuses a silent mock-provider default (fail-closed).
    # The CLI passes mock explicitly as its
    # default -- a conscious CLI choice, not a library default.
    #
    # LLMKIT_PROVIDER is wired into the client's default_provider,
    # which (a) satisfies the library's fail-closed validate() and
    # (b) lets `llmkit models` list a real provider without
    # --provider. It does NOT apply to model strings: a bare model
    # name (no provider prefix) always raises LLMKitRequestError in
    # parse_model (fail-closed) -- default_provider never
    # rescues prefixless strings. When --model or LLMKIT_MODEL
    # carries a provider prefix, the prefix is the routing authority
    # and default_provider is unused.
    return LLMClient(
        default_provider=_provider or DEFAULT_PROVIDER,
        # The resolved values ARE the client's defaults; the falsy
        # face rides the constructor's env fallback + the typed
        # no-model law (never a silent mock-model injection: a real
        # provider must not answer model-less calls from a mock
        # model string).
        default_model=_chat_model,
        default_embed_model=_embed_model,
        provider_configs=provider_configs,
    )


# Cleanup stack for client resources. Each handler calls
# build_client_tracked() which pushes the new client onto the
# stack. The stack's close() runs all registered cleanups in LIFO
# order on process exit (via atexit) -- if multiple clients were
# created in one process, all of them get closed. Unlike the
# previous _cli_client global (which only tracked the most recent
# client), this leaks nothing.
_cleanup_stack: contextlib.ExitStack = contextlib.ExitStack()

# The tracked builders' one lock: ExitStack.enter_context is not
# thread-safe, and the check-then-set atexit flag reads the same
# race -- both mutations hold the lock whole, so a concurrent
# caller can neither drop a cleanup nor double-register atexit.
_cleanup_lock = threading.Lock()


_atexit_registered: bool = False


def _ensure_atexit_registered() -> None:
    """Register the cleanup stack with atexit on first use.

    Deferred from import time to first use, so importing ``llmkit.cli`` registers
    nothing with atexit (it only creates the empty ExitStack below).
    Call under ``_cleanup_lock``.
    """
    global _atexit_registered
    if not _atexit_registered:
        atexit.register(_cleanup_stack.close)
        _atexit_registered = True


def build_client_tracked(opts: ProviderOptions) -> LLMClient:
    """Build client and register it for cleanup on exit.

    The returned client is registered with the global cleanup
    stack, so it will be closed when the process exits. The
    stack is LIFO: if multiple clients are created in one
    process, they close in reverse order. The registration
    (atexit flag + stack entry) is atomic under
    ``_cleanup_lock``: concurrent callers register every client
    exactly once.
    """
    with _cleanup_lock:
        _ensure_atexit_registered()
        return _cleanup_stack.enter_context(_build_client(opts))


def build_client_untracked(opts: ProviderOptions) -> LLMClient:
    """Build a client WITHOUT process-exit tracking: for the owned
    faces that manage their own lifecycle (the bench's per-worker
    pool closes its own products). The tracked builder stays the
    handler face -- a worker client must not ride a global stack its
    own owner will close again.
    """
    return _build_client(opts)


def require_capability(model: str, capability: str, client: LLMClient) -> bool:
    """The one capability-check ritual. Prints the reason to
    stderr and returns False when the model lacks the capability; the caller
    returns its own failure value (exit code or None)."""
    ok, reason = check_model_capability(model, capability, client)
    if not ok:
        print(f"Error: {reason}", file=sys.stderr)
    return ok


def _flag_or_env(
    opts: ProviderOptions,
    attr: str,
    env: str,
) -> str | None:
    """The flag-or-env resolution body, written once: the argparse
    value, else the env value, else None. An empty flag or env value
    is "no value": None, never an empty string."""
    return getattr(opts, attr) or os.getenv(env) or None


def resolve_provider(opts: ProviderOptions) -> str | None:
    """opts.provider or LLMKIT_PROVIDER -- the provider axis of the
    flag-or-env chain, WITHOUT the "mock" default: each caller decides
    where the default fires (_build_client's default_provider and
    cmd_models' listing provider both use the one DEFAULT_PROVIDER
    constant; cmd_estimate errors instead of defaulting)."""
    return opts.provider or os.getenv(LLMKIT_PROVIDER) or None


# (capability, argparse dest, env var) per model-resolution axis. The
# three former branches of resolve_model are this table -- the same
# _flag_or_env body runs per row; chat and complete share the default
# model axis (the fall-through below).
_MODEL_AXES: tuple[tuple[str, str, str], ...] = (
    ("embed", "embed_model", LLMKIT_EMBED_MODEL),
    ("transcribe", "transcribe_model", LLMKIT_TRANSCRIBE_MODEL),
    ("speak", "speak_model", LLMKIT_SPEAK_MODEL),
)


def resolve_model(
    opts: ProviderOptions,
    *,
    capability: str,
) -> str | None:
    """Return the model string for the given capability.

    ``chat``, ``complete`` and ``estimate`` read the default model
    axis (``opts.model`` or LLMKIT_MODEL; the estimate surface is a
    documented alias of the default axis, not its own flag).
    ``embed`` uses ``opts.embed_model`` (or LLMKIT_EMBED_MODEL).
    ``transcribe`` uses ``opts.transcribe_model`` (or
    LLMKIT_TRANSCRIBE_MODEL). ``speak`` uses ``opts.speak_model``
    (or LLMKIT_SPEAK_MODEL).

    An unknown capability raises LLMKitConfigurationError. An empty
    flag or env value is "no value": None, never an empty model
    string.
    """
    if capability in ("chat", "complete", "estimate"):
        # The documented aliases of the default model axis (the chat,
        # complete and estimate surfaces all read --model /
        # LLMKIT_MODEL).
        return _flag_or_env(opts, "model", LLMKIT_MODEL)
    for cap, attr, env in _MODEL_AXES:
        if capability == cap:
            return _flag_or_env(opts, attr, env)
    raise LLMKitConfigurationError(
        f"unknown model-resolution capability: {capability!r}"
    )


def read_all_inputs(
    paths: list[str],
    reader: Callable[[str], tuple[bytes | None, str | None]],
) -> list[bytes] | None:
    """Read every input path via ``reader``; fail on the first error.

    The read-each-file loop shared by ``cmd_transcribe`` (audio
    reader) and ``cmd_embed_images`` (image reader): iterate the
    paths, read through the capped reader, print ``Error: {err}`` and
    return None on the first failure (the caller maps that to
    EXIT_USAGE_ERROR). Reading everything before any client
    construction is the shared fail-early shape.
    """
    payloads: list[bytes] = []
    for path_str in paths:
        data, err = reader(path_str)
        if data is None:
            print(f"Error: {err}", file=sys.stderr)
            return None
        payloads.append(data)
    return payloads
