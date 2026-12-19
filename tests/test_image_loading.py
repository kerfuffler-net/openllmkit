"""Tests for ``cli_helpers.read_image_file``.

The exception handling catches
``(OSError, ValueError)`` so paths with embedded null
bytes and other invalid-path cases don't crash the CLI
with a traceback. These tests cover the two
exception-broadening paths (open + size cap) and the
"no traceback" guarantee.

``read_image_file`` now
returns ``(bytes, error)`` instead of ``bytes | None``
with a side-effect print. The error is surfaced by the
caller (stderr at process startup, SlashResult in the
REPL), so these tests assert on the returned error
string rather than captured stderr.

The happy-path and size-cap tests live in
``test_cli.py`` (they exercise the helper through the
CLI's image-loop integration). This file is
focused on the exception-handling behavior.
"""

from __future__ import annotations

import pytest

from llmkit.cli_helpers.images import read_image_file


def test_read_image_file_handles_null_byte_in_path(capsys, tmp_path):
    """A path with an embedded null byte raises ValueError on
    os.stat on Linux. The helper catches it,
    prints a stderr message, and returns None.
    """
    null_path = str(tmp_path / "ok\x00bad.png")
    data, err = read_image_file(null_path)
    assert data is None
    assert err is not None
    assert "cannot read image" in err
    # The path is in the error string (with the null byte
    # embedded in the string repr).
    assert "ok" in err
    assert "bad.png" in err
    # The helper no longer prints;
    # the caller surfaces the error.
    captured = capsys.readouterr()
    assert captured.err == ""


def test_read_image_file_handles_permission_error(capsys, tmp_path):
    """os.stat raises PermissionError (OSError subclass)
    on an unreadable file. Pre-existing behavior, but the
    test pins the contract: prints + returns None."""
    if not hasattr(__import__("os"), "geteuid"):
        pytest.skip("POSIX-only test")
    import os
    if os.geteuid() == 0:
        # Root bypasses permission checks; the test
        # wouldn't exercise the path.
        pytest.skip("running as root")
    target = tmp_path / "locked.png"
    target.write_bytes(b"x")
    target.chmod(0o000)
    try:
        data, err = read_image_file(str(target))
    finally:
        target.chmod(0o644)
    assert data is None
    assert err is not None
    assert "cannot read image" in err
    # The helper no longer prints.
    captured = capsys.readouterr()
    assert captured.err == ""


def test_read_image_file_size_cap_prints_and_returns_none(capsys, tmp_path):
    """A file larger than MAX_IMAGE_BYTES returns None with
    a clear stderr message (pinned: the size cap and the
    expected hint are present in the message)."""
    from llmkit.cli_helpers.images import MAX_IMAGE_BYTES

    big = tmp_path / "big.png"
    # Write just over the cap. Don't actually allocate
    # MAX_IMAGE_BYTES -- write a sparse file by lying
    # about the size is tricky in tmp_path; instead write
    # MAX_IMAGE_BYTES + 1 explicitly. Tests are slow but
    # this is the only honest way to exercise the cap.
    big.write_bytes(b"\x00" * (MAX_IMAGE_BYTES + 1))
    data, err = read_image_file(str(big))
    assert data is None
    assert err is not None
    assert str(MAX_IMAGE_BYTES) in err
    assert f"{MAX_IMAGE_BYTES // (1024 * 1024)} MB" in err
    # The helper no longer prints.
    captured = capsys.readouterr()
    assert captured.err == ""


def test_over_cap_message_derives_mb_from_the_constant(monkeypatch, tmp_path):
    """The MB figure in the over-cap message is derived from
    MAX_IMAGE_BYTES, never a hardcoded literal: at a non-20-MiB cap
    the message names the derived figure and not the stale one."""
    import llmkit.cli_helpers.images as images

    monkeypatch.setattr(images, "MAX_IMAGE_BYTES", 7 * 1024 * 1024)
    big = tmp_path / "big7.png"
    big.write_bytes(b"\x00" * (7 * 1024 * 1024 + 1))
    data, err = read_image_file(str(big))
    assert data is None
    assert err is not None
    assert "7 MB" in err
    assert "20 MB" not in err
    # The byte figure is exact.
    assert str(7 * 1024 * 1024) in err
