"""Direct provider SDK adapters (no LangChain).

Each adapter speaks directly to its official provider SDK — ``openai`` for
OpenAI and the 8 OpenAI-compatible providers, ``anthropic`` for Claude, and
``google.genai`` for Gemini — and returns normalized :class:`ChatResult` /
:class:`StreamChunk` objects plus exact provider-reported usage and cost.
"""

from tee_gateway.providers.types import (
    ChatRequestOptions,
    ChatResult,
    StreamChunk,
    as_mapping,
    parse_data_uri,
)

__all__ = [
    "ChatRequestOptions",
    "ChatResult",
    "StreamChunk",
    "as_mapping",
    "parse_data_uri",
]
