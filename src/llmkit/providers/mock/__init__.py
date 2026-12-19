"""Mock provider package.

``provider.py`` holds ``MockLLMProvider``; ``data.py`` the CallRecord log entry,
the built-in models and default responses; ``transport.py`` the canned-response
fake HTTP client and payload helpers. Import helpers from their concrete modules.
"""

from __future__ import annotations

from llmkit.providers.mock.data import CallRecord
from llmkit.providers.mock.provider import MockLLMProvider

__all__ = ["CallRecord", "MockLLMProvider"]
