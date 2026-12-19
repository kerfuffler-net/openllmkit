"""The shared bounded-read primitive for the media loaders.

``read_audio_file`` (audio.py) and ``read_image_file`` (images.py)
are thin wrappers over ``read_capped_file``: the open / read-cap+1 /
post-read length-check body is written once here; each loader owns
its cap source and its error wording.
"""

from __future__ import annotations

from typing import Callable
import os

# The CLI's shared text-file ceiling (bytes): every CLI text-file read
# rides this primitive with this cap, so a rogue file cannot grow a
# CLI process however large the filesystem face is.
DEFAULT_MAX_TEXT_BYTES = 1_000_000


def read_capped_file(
    path: str,
    cap: int,
    *,
    cannot_read: Callable[[str, BaseException], str],
    over_cap: Callable[[str, int], str],
) -> tuple[bytes | None, str | None]:
    """Read a file with a size cap, bounded at read time.

    Returns ``(data, None)`` on success or ``(None, error)`` when the
    file is unreadable or larger than the cap. The read itself is
    bounded (cap + 1 bytes), so a file that grows while it is being
    read can never be loaded whole; no stat-then-read race exists
    (the post-read ``len(data) > cap`` check is the real OOM guard --
    it counts the bytes actually loaded).

    The two error messages are the caller's (each loader keeps its
    exact user-facing wording): ``cannot_read(path, e)`` for a failed
    open/read, ``over_cap(path, cap)`` for the size cap. Returning
    the error instead of printing it keeps the error channel
    consistent: every call site surfaces it through its own path.
    """
    if cap < 0:
        # Negative caps are refused at the door: f.read(<0) reads the
        # whole file, so a negative cap would make this primitive
        # unbounded.
        raise ValueError(f"cap must be non-negative, got {cap}")
    try:
        # Shell-style paths expand at the one home beside the bench's
        # own expanduser (_load_prompts), so a media path resolves
        # ~/... exactly like every other CLI file path.
        with open(os.path.expanduser(path), "rb") as f:
            data = f.read(cap + 1)
    except (OSError, ValueError) as e:
        return None, cannot_read(path, e)
    if len(data) > cap:
        return None, over_cap(path, cap)
    return data, None