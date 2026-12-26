"""Audio loading helper: read_audio_file, default_cap."""

from __future__ import annotations

from llmkit.cli_helpers.capped_read import read_capped_file


def default_cap() -> int:
    """The audio byte cap the CLI enforces.

    The CLI builds no ClientConfig, so the class attribute IS the
    effective cap on both sides of the check (the client's own audio
    gate reads the same default when no config sets one); a caller
    may override per call via ``read_audio_file(max_bytes=...)``.
    """
    from llmkit import ClientConfig, LLMKitConfigurationError

    cap = int(ClientConfig.max_audio_bytes)
    if cap < 1:
        # The config's validate() law: a non-positive cap rejects
        # every non-empty input.
        raise LLMKitConfigurationError(
            f"max_audio_bytes must be a positive int, got {cap!r}"
        )
    return cap


def read_audio_file(path: str, max_bytes: int | None = None) -> tuple[bytes | None, str | None]:
    """Read an audio file with a size cap, bounded at read time.

    Returns ``(data, None)`` on success or ``(None, error)`` when the file is unreadable or
    larger than the cap. The read itself is bounded (cap + 1 bytes), so a file that grows
    while it is being read can never be loaded whole; no stat-then-read race exists.

    The open/read/check body is the shared ``read_capped_file``
    (cli_helpers/capped_read.py); this wrapper supplies the audio cap
    (ClientConfig's max_audio_bytes default, overridable per call) and
    the error wording.
    """
    from llmkit import LLMKitConfigurationError

    try:
        cap = default_cap() if max_bytes is None else max_bytes
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            # An explicit cap rides the same law the client gate
            # carries: bool is a flag, never a byte count; zero reads
            # nothing and negatives are unbounded in the primitive.
            raise LLMKitConfigurationError(
                f"max_audio_bytes must be a positive integer, got {cap!r}")
    except LLMKitConfigurationError as e:
        return None, str(e)
    return read_capped_file(
        path,
        cap,
        cannot_read=lambda p, e: f"cannot read {p!r}: {e}",
        over_cap=lambda p, c: f"{p!r} exceeds max_audio_bytes={c}",
    )