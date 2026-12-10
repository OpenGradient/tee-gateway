"""Shared types and helpers for direct LLM provider adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from tee_gateway.model_registry import ModelConfig


@dataclass(frozen=True)
class ChatRequestOptions:
    """Provider-agnostic request options resolved by the gateway."""

    model: str
    cfg: ModelConfig
    temperature: Optional[float]
    max_tokens: int
    tools: list[dict[str, Any]] = field(default_factory=list)
    response_format: Optional[dict[str, Any]] = None
    reasoning_effort: Optional[str] = None
    image_config: Optional[dict[str, Any]] = None
    force_responses_api: bool = False
    enable_prompt_cache: bool = True
    prompt_cache_key: Optional[str] = None


@dataclass
class ChatResult:
    """Normalized non-streaming result from any provider adapter."""

    content: str = ""
    images: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: Optional[dict[str, Any]] = None
    finish_reason: str = "stop"


@dataclass
class StreamChunk:
    """One normalized streaming event from any provider adapter.

    ``tool_call_deltas`` carry OpenAI-format streaming tool call fragments:
    ``{"index": int, "id": str, "name": str, "arguments": str}``.
    ``usage``, when present, is always a complete snapshot (the controller
    keeps the latest non-None usage rather than summing chunks).
    """

    text: str = ""
    images: list[str] = field(default_factory=list)
    tool_call_deltas: list[dict[str, Any]] = field(default_factory=list)
    usage: Optional[dict[str, Any]] = None
    finish_reason: Optional[str] = None


def as_mapping(value: Any) -> Mapping[str, Any] | None:
    """Return *value* as a Mapping (converting Pydantic models via ``model_dump``)."""
    if isinstance(value, Mapping):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        return dumped if isinstance(dumped, Mapping) else None
    return None


def parse_data_uri(uri: str) -> Optional[tuple[str, str]]:
    """Parse ``data:<mime>;base64,<data>`` into ``(mime_type, base64_data)``."""
    if not isinstance(uri, str) or not uri.startswith("data:"):
        return None
    try:
        header, data = uri.split(",", 1)
    except ValueError:
        return None
    if ";base64" not in header:
        return None
    mime_type = header[len("data:") :].split(";", 1)[0]
    return mime_type, data
