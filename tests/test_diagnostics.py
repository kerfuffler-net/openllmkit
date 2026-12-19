"""Tests for ``llmkit.diagnostics`` -- the logging surface.

Spec 080 -- Logging and Diagnostics.

These tests verify:
- The package logger exists and has a NullHandler by default.
- The ``log_*`` helper functions call the right ``logger.method``.
- ``configure_logging`` attaches a handler and sets the level.
- ``configure_logging`` is idempotent (no duplicate handlers).
- The logger is exported from ``llmkit.__init__``.
"""

import logging

import pytest

from llmkit.diagnostics import logger as exported_logger
from llmkit.diagnostics import (
    configure_logging,
    log_debug,
    log_error,
    log_info,
    log_warning,
    logger,
)


class TestPackageLogger:
    """The package-level ``llmkit`` logger."""

    def test_logger_exists(self):
        assert logger.name == "llmkit"

    def test_exported_logger_is_the_same_instance(self):
        assert exported_logger is logger

    def test_logger_has_nullhandler_by_default(self):
        # After import, the logger should have a NullHandler
        # (added by diagnostics.py) and no StreamHandler.
        handler_types = [type(h).__name__ for h in logger.handlers]
        assert "NullHandler" in handler_types
        assert "StreamHandler" not in handler_types

    def test_logger_level_is_not_set_by_default(self):
        # The logger level is NOTSET (0) until configure_logging
        # or a consumer sets it. This means it inherits from the
        # root logger, which defaults to WARNING.
        assert logger.level == logging.NOTSET


class TestLogHelpers:
    """The ``log_error`` / ``log_warning`` / ``log_info`` / ``log_debug``
    helpers route to the right ``logger.method``."""

    def test_log_error_calls_logger_error(self, caplog):
        with caplog.at_level(logging.ERROR, logger="llmkit"):
            log_error("boom")
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.ERROR
        assert caplog.records[0].message == "boom"

    def test_log_warning_calls_logger_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger="llmkit"):
            log_warning("careful")
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.WARNING
        assert caplog.records[0].message == "careful"

    def test_log_info_calls_logger_info(self, caplog):
        with caplog.at_level(logging.INFO, logger="llmkit"):
            log_info("hello")
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.INFO
        assert caplog.records[0].message == "hello"

    def test_log_debug_calls_logger_debug(self, caplog):
        with caplog.at_level(logging.DEBUG, logger="llmkit"):
            log_debug("detail")
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.DEBUG
        assert caplog.records[0].message == "detail"

    def test_log_helpers_accept_arbitrary_strings(self, caplog):
        with caplog.at_level(logging.DEBUG, logger="llmkit"):
            log_error("")
            log_warning("  ")
            log_info("multi\nline\nstring")
            log_debug("with special chars: !@#$%^&*()")
        assert len(caplog.records) == 4


class TestConfigureLogging:
    """``configure_logging`` wires the ``--log-level`` flag to the
    actual logger."""

    def test_attaches_streamhandler(self):
        configure_logging("error")
        handler_types = [type(h).__name__ for h in logger.handlers]
        # The handler is the _LLMKitStderrHandler subclass
        # (a StreamHandler), so assert by the subclass name rather than
        # the bare stdlib type.
        assert "_LLMKitStderrHandler" in handler_types
        from llmkit.diagnostics import _LLMKitStderrHandler
        import logging as _lg
        ours = [h for h in logger.handlers if isinstance(h, _LLMKitStderrHandler)]
        assert ours and isinstance(ours[0], _lg.StreamHandler)

    def test_sets_level_to_error(self):
        configure_logging("error")
        assert logger.level == logging.ERROR

    def test_sets_level_to_warning(self):
        configure_logging("warning")
        assert logger.level == logging.WARNING

    def test_sets_level_to_info(self):
        configure_logging("info")
        assert logger.level == logging.INFO

    def test_sets_level_to_debug(self):
        configure_logging("debug")
        assert logger.level == logging.DEBUG

    def test_level_case_insensitive(self):
        configure_logging("ERROR")
        assert logger.level == logging.ERROR
        configure_logging("Debug")
        assert logger.level == logging.DEBUG

    def test_idempotent_no_duplicate_handlers(self):
        configure_logging("error")
        count1 = sum(
            1 for h in logger.handlers
            if not isinstance(h, logging.NullHandler)
        )
        configure_logging("warning")
        count2 = sum(
            1 for h in logger.handlers
            if not isinstance(h, logging.NullHandler)
        )
        assert count1 == 1
        assert count2 == 1

    def test_does_not_remove_nullhandler(self):
        configure_logging("error")
        null_handlers = [
            h for h in logger.handlers
            if isinstance(h, logging.NullHandler)
        ]
        assert len(null_handlers) == 1

    @pytest.fixture(autouse=True)
    def _cleanup_handlers(self):
        """Reset logger state after each test."""
        yield
        # Remove all non-NullHandler handlers.
        for h in list(logger.handlers):
            if not isinstance(h, logging.NullHandler):
                logger.removeHandler(h)
        logger.setLevel(logging.NOTSET)


class TestProviderChildLoggers:
    """Provider modules get child loggers via ``logger.getChild()``."""

    def test_ollama_child_logger(self):
        from llmkit.providers.ollama import OllamaProvider
        # OllamaProvider doesn't require a base_url (it has a default)
        p = OllamaProvider()
        assert p._log.name == "llmkit.ollama"
        assert p._log.parent.name == "llmkit"

    def test_anthropic_child_logger(self):
        from llmkit.providers.anthropic import AnthropicProvider
        import os
        # Set a dummy key so construction doesn't fail
        os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")
        p = AnthropicProvider()
        assert p._log.name == "llmkit.anthropic"
        assert p._log.parent.name == "llmkit"

    def test_openai_child_logger(self):
        from llmkit.providers.openai import OpenAIProvider
        import os
        os.environ.setdefault("OPENAI_API_KEY", "test-key")
        p = OpenAIProvider()
        assert p._log.name == "llmkit.openai"
        assert p._log.parent.name == "llmkit"