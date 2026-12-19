"""OpenAI provider package.

``provider.py`` holds ``OpenAIProvider``; ``convert.py`` the
payload/response conversion helpers and constants; ``sse.py`` the
streaming event machinery. Import helpers from their concrete
modules.
"""

from __future__ import annotations

from llmkit.providers.openai.provider import OpenAIProvider

__all__ = ["OpenAIProvider"]
