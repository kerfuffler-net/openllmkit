"""vLLM provider package (spec 112).

``provider.py`` holds ``VllmProvider`` (an OpenAIProvider subclass --
the wire is inherited); ``convert.py`` the vLLM payload/response
helpers with the provider-key-aware lookups and the
reasoning field's extraction (either spelling -- engine ``reasoning``
or doc-standard ``reasoning_content``). Streaming routes through the
shared ``llmkit.stream_template`` (the package has no sse.py of its own).
Import helpers from their concrete
modules.
"""

from __future__ import annotations

from llmkit.providers.vllm.provider import VllmProvider

__all__ = ["VllmProvider"]