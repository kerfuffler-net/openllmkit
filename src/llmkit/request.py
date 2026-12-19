"""CompletionRequest: the one value object below the public client boundary.

The public client surface keeps keyword arguments. The client engine builds ONE frozen
``CompletionRequest`` per call and hands it to the provider's ``complete`` /
``acomplete`` / ``complete_stream`` / ``acomplete_stream``. Adding a request field is then
one dataclass edit, not a signature change at every provider and template method.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from llmkit.messages import Message
    from llmkit.model_info import ModelInfo
    from llmkit.types import ResponseSchema, Tool, ToolChoice


@dataclass(frozen=True)
class CompletionRequest:
    """Everything one completion call carries. ``None`` means "not set"."""

    model: str
    messages: "list[Message]"
    options: dict[str, Any] | None = None
    format_schema: "dict[str, Any] | ResponseSchema | None" = None
    tools: "list[Tool] | None" = None
    tool_choice: "ToolChoice | str | dict[str, Any] | None" = None
    seed: int | None = None
    stop: list[str] | None = None
    reasoning: str | dict[str, Any] | None = None
    include_reasoning: bool | None = None
    output_cap: int | None = None
    model_info: "ModelInfo | None" = None
    structured_output: bool | None = None
