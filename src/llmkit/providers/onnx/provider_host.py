"""The shared type-only host declaration for the onnx modality mixins.

``OnnxProvider`` owns the runtime state (recipe table, model dir,
per-task caches, the session lock, path confinement); each mixin
composes onto this single base whose bare annotations declare the
members the mixins read -- no runtime attributes, one home for the
host contract (was three module-local twin declarations).
"""

from __future__ import annotations

import threading

from pathlib import Path
from typing import Any, Callable


class ProviderHost:
    """The type-only host face the onnx mixins compose onto: bare
    annotations declare the members the mixins read without creating
    any runtime attribute; the concrete class supplies every member.
    The member set is the UNION (one home, deliberately): each mixin
    reads its own subset -- the embedding face never touches the
    speaker/transcriber caches."""

    provider_key: str
    _recipes: dict[str, Any]
    _model_dir: Path
    _sessions: dict[str, Any]
    _speakers: dict[str, Any]
    _transcribers: dict[str, Any]
    _session_lock: threading.Lock
    _resolve_within: Callable[..., Path]
