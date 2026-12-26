"""Regression pins for the registry-derived provider lists and
the visible fail-open capability checks:

- registry-derived lists: hardcoded provider key lists duplicated across CLI modules.
  ``pricing.py`` carried a ``_PROVIDERS`` tuple and ``cli.py``'s
  stream-timeout loop carried a hardcoded 4-tuple -- a provider added
  with a data file but not added to the tuple silently disappeared.
  Both are now derived: pricing from the bundled data directory, the
  CLI loop from ``list_providers()``.
- visible fail-open: on the explicit ``inherit`` opt-out (the default
  is fail-closed), the capability check's fail-open paths (list call
  fails, non-iterable result, entries without .id) returned
  ``(True, "")`` silently, masking real provider regressions. They
  now log a warning on every skip.
"""

from __future__ import annotations

import logging
from pathlib import Path


_REPO = Path(__file__).resolve().parent.parent
_CLI_SRC = _REPO / "src" / "llmkit" / "cli_client.py"
_PRICING_SRC = _REPO / "src" / "llmkit" / "pricing.py"
_DATA_DIR = _REPO / "src" / "llmkit" / "data"


# --- registry-derived provider lists ---------------------------------------


def test_pricing_has_no_hardcoded_provider_tuple():
    """The old hardcoded ``_PROVIDERS = ("openai", ...)`` tuple is gone.
    Check for the assignment, not the bare name (a docstring may mention
    the historical name)."""
    src = _PRICING_SRC.read_text(encoding="utf-8")
    assert "_PROVIDERS: tuple" not in src
    assert '("openai", "anthropic", "gemini", "ollama")' not in src


def test_cli_stream_timeout_loop_is_table_derived():
    """The --stream-timeout loop must iterate the PROVIDER_FLAGS table, not a
    hardcoded tuple (and not a registry walk either)."""
    src = _CLI_SRC.read_text(encoding="utf-8")
    # The old hardcoded 4-tuple must be gone.
    assert '("ollama", "anthropic", "openai", "gemini")' not in src
    assert "row[2] for row in PROVIDER_FLAGS" in src
    assert "list_providers" not in src


# --- fail-open skips are visible -------------------------------------------


def test_capability_fail_open_logs_warning_on_list_error(caplog, monkeypatch):
    """When list_models_full raises a transport/auth error, the check
    fails open (True, "") AND logs a warning naming the provider and
        model (the skip is visible)."""
    from llmkit.cli_helpers.capability import check_model_capability
    from llmkit.errors import LLMKitProviderError

    class _BrokenClient:
        def list_models_full(self, *, provider):
            raise LLMKitProviderError(provider, 503, "upstream unavailable")

    with caplog.at_level(logging.WARNING, logger="llmkit.cli_helpers.capability"):
        ok, reason = check_model_capability(
            "openai/gpt-5.2", "completion", _BrokenClient(),
            policy="inherit",
        )
    assert (ok, reason) == (True, "")
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings, "fail-open skip did not log a warning"
    msg = " ".join(r.getMessage() for r in warnings)
    assert "fail-open" in msg
    assert "openai" in msg
    assert "openai/gpt-5.2" in msg


def test_capability_fail_open_logs_warning_on_non_iterable(caplog):
    """A provider returning a non-iterable model list fails open with
    a visible warning."""
    from llmkit.cli_helpers.capability import check_model_capability

    class _NoneClient:
        def list_models_full(self, *, provider):
            return None  # broken provider shape

    with caplog.at_level(logging.WARNING, logger="llmkit.cli_helpers.capability"):
        ok, reason = check_model_capability(
            "openai/gpt-5.2", "completion", _NoneClient(),
            policy="inherit",
        )
    assert (ok, reason) == (True, "")
    assert any(
        r.levelno == logging.WARNING and "fail-open" in r.getMessage()
        for r in caplog.records
    ), "non-iterable fail-open did not log a warning"


def test_capability_fail_open_logs_warning_on_missing_id(caplog):
    """Model entries without a .id attribute fail open with a visible
    a visible warning -- this is the response-shape-change regression case
    the finding was about."""
    from llmkit.cli_helpers.capability import check_model_capability

    class _Entry:
        pass  # no .id attribute

    class _BogusClient:
        def list_models_full(self, *, provider):
            return [_Entry(), _Entry()]

    with caplog.at_level(logging.WARNING, logger="llmkit.cli_helpers.capability"):
        ok, reason = check_model_capability(
            "openai/gpt-5.2", "completion", _BogusClient(),
            policy="inherit",
        )
    assert (ok, reason) == (True, "")
    assert any(
        r.levelno == logging.WARNING and "fail-open" in r.getMessage()
        for r in caplog.records
    ), "missing-.id fail-open did not log a warning"
