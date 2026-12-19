"""Logging and diagnostics for the ``llmkit`` package.

This module owns the package-level logger and the helper functions
that replace ad-hoc ``print(..., file=sys.stderr)`` calls in the
library layer. The CLI layer keeps its user-facing output (errors,
timing, usage, REPL text) as ``print()`` calls -- those are CLI
output, not diagnostics. Only library-layer diagnostics (provider
warnings, debug observability) route through the logger.

Design:

- The logger is created with no handlers. Library consumers see no
  output unless they attach a handler. The CLI attaches a
  ``StreamHandler(sys.stderr)`` via :func:`configure_logging`.
- ``log_error`` / ``log_warning`` / ``log_info`` / ``log_debug`` are
  thin wrappers over ``logger.error`` / ``logger.warning`` /
  ``logger.info`` / ``logger.debug``.
- Provider modules get child loggers via ``logger.getChild(name)``.
- The logger lives ONLY in ``llmkit.diagnostics`` -- the package root
  re-exports no diagnostics names (spec 080; the root logger export
  never landed). Consumers attach handlers via
  ``llmkit.diagnostics.logger``.
"""

import logging as _stdlib_logging
import sys
from typing import TextIO

from llmkit.errors import LLMKitRequestError

__all__ = [
    "logger",
    "log_error",
    "log_warning",
    "log_info",
    "log_debug",
    "configure_logging",
]

# Package-level logger. No handlers by default -- the CLI attaches
# one via configure_logging(), library consumers attach their own.
# propagate stays True (the stdlib convention): a consumer that
# configures root logging sees library diagnostics at their own
# levels; the NullHandler only suppresses the "no handler" fallback
# warning at import. A handler-less consumer sees nothing.
logger = _stdlib_logging.getLogger("llmkit")
logger.addHandler(_stdlib_logging.NullHandler())

# Recognized logging level names (case-insensitive input).
_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def log_error(msg: str) -> None:
    """Log an error message (level=ERROR)."""
    logger.error(msg)


def log_warning(msg: str) -> None:
    """Log a warning message (level=WARNING)."""
    logger.warning(msg)


def log_info(msg: str) -> None:
    """Log an informational message (level=INFO)."""
    logger.info(msg)


def log_debug(msg: str) -> None:
    """Log a debug message (level=DEBUG)."""
    logger.debug(msg)


class _LLMKitStderrHandler(_stdlib_logging.StreamHandler[TextIO]):
    """The stderr handler configure_logging attaches.

    A small module-level subclass (not function-local) so ``isinstance``
    reliably identifies OUR handlers on repeated calls; no string
    key pollutes the handler namespace. Parameterized with TextIO
    (the stream type; the only stream this handler is ever built
    from is sys.stderr) to satisfy --disallow-any-generics.
    """


def configure_logging(level: str) -> None:
    """Attach a stderr handler to the package logger and set the level.

    Called by the CLI entry point in ``cli.py:main()`` to wire the
    ``--log-level`` flag to the actual logger.

    Args:
        level: One of ``"debug"``, ``"info"``, ``"warning"``,
            ``"error"``, ``"critical"`` (case-insensitive).

    Raises:
        LLMKitRequestError: If *level* is not an accepted logging
        level name (per-call caller input, not a stdlib contract).
    """
    upper = level.upper() if isinstance(level, str) else None
    if upper is None or upper not in _VALID_LOG_LEVELS:
        raise LLMKitRequestError(
            f"Invalid log level {level!r}; expected one of: "
            f"{', '.join(sorted(_VALID_LOG_LEVELS))}"
        )

    handler = _LLMKitStderrHandler(sys.stderr)
    handler.setFormatter(
        _stdlib_logging.Formatter("%(levelname)s %(name)s: %(message)s")
    )
    # Remove only OUR handlers on repeated calls (identified by the
    # handler subclass). We must NOT remove handlers a
    # library consumer attached independently -- that would silently
    # disable user-configured logging.
    for h in list(logger.handlers):
        if isinstance(h, _LLMKitStderrHandler):
            logger.removeHandler(h)
    logger.addHandler(handler)
    logger.setLevel(level.upper())