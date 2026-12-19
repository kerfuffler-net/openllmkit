"""Audio loading helper: read_audio_file, default_cap."""

from __future__ import annotations

from llmkit.cli_helpers.capped_read import read_capped_file


def default_cap() -> int:
    """The audio byte cap the CLI enforces: ClientConfig's max_audio_bytes default."""
    from llmkit import ClientConfig

    return int(ClientConfig.max_audio_bytes)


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
    cap = default_cap() if max_bytes is None else max_bytes
    return read_capped_file(
        path,
        cap,
        cannot_read=lambda p, e: f"cannot read {p!r}: {e}",
        over_cap=lambda p, c: f"{p!r} exceeds max_audio_bytes={c}",
    )