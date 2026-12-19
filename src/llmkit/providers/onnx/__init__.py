"""The onnx provider package; re-exports ONLY the Provider class.

The modality faces live in sibling mixins (``embedding_api.py``,
``transcription_api.py``, ``synthesis_api.py``) that ``OnnxProvider``
composes on.
"""

from llmkit.providers.onnx.provider import OnnxProvider

__all__ = ["OnnxProvider"]
