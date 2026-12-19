"""Image loading helpers — read_image_file, guess_media_type, MAX_IMAGE_BYTES."""

from __future__ import annotations

from pathlib import Path

from llmkit.cli_helpers.capped_read import read_capped_file

# Hard cap on image bytes. A multi-GB file passed via --image or
# /image must fail with a clear error instead of OOM-ing the
# process; the read is bounded at cap+1 so the check is post-read
# (it counts the bytes actually loaded).
MAX_IMAGE_BYTES = 20 * 1024 * 1024

# Hard cap on images per request, shared by complete, chat and /image.
MAX_IMAGES = 4


def image_cap_error(count: int) -> str | None:
    """The shared MAX_IMAGES over-cap error line, or None when within cap.

    One home for the 4-image cap check complete.py, repl.py, and
    cli_slash/_session.py all enforce: the caller passes the number
    of images requested (or queued); within cap returns None, over
    cap returns the user-facing error string (the caller surfaces it
    through its own channel -- stderr at process startup, SlashResult
    in the REPL).
    """
    if count <= MAX_IMAGES:
        return None
    return f"Error: too many images ({count}); hard cap is {MAX_IMAGES}"


def read_image_file(path: str) -> tuple[bytes | None, str | None]:
    """Read an image file from disk with a size cap.

    Returns ``(data, None)`` on success, or ``(None, error)`` if the
    file is missing / unreadable / larger than ``MAX_IMAGE_BYTES``.
    The error is a user-facing string; the caller decides how to
    surface it (stderr at process startup, SlashResult in the REPL).

    Returning the error instead of printing it keeps the error
    channel consistent: every call site surfaces it through its own
    path, and no caller's error is silently dropped if the dispatcher
    stops printing.

    The size check is post-read, not a pre-read ``os.stat``: a
    stat-based check would be a TOCTOU race window (the file could
    grow between stat and read) and is redundant with the
    post-read ``len(data) > MAX_IMAGE_BYTES`` check, which is
    the real OOM guard (it actually counts the bytes we'd
    load). Read-and-check is sufficient.

    The open/read/check body is the shared ``read_capped_file``
    (cli_helpers/capped_read.py -- the same primitive
    ``read_audio_file`` wraps); this wrapper supplies the hard image
    cap and the image error wording.
    """
    return read_capped_file(
        path,
        MAX_IMAGE_BYTES,
        cannot_read=lambda p, e: f"cannot read image {p}: {e}",
        over_cap=lambda p, c: (
            f"image {p} exceeds the "
            f"{MAX_IMAGE_BYTES / (1024 * 1024):g} MB "
            f"({c} bytes) hard cap. "
            f"Resize the image and try again."
        ),
    )


def guess_media_type(path: str) -> str:
    """Best-effort media type for an image path.

    A recognized extension maps to its type; an unrecognized one
    rides the honest generic label -- a guessed wrong image type
    produces a provider-side rejection instead of a clear local
    face."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".png":
        return "image/png"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".gif":
        return "image/gif"
    if ext == ".webp":
        return "image/webp"
    return "application/octet-stream"  # unknown: honest generic, never a wrong png label