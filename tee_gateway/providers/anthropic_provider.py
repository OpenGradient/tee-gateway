"""Direct Anthropic provider adapter (``anthropic`` SDK).

Speaks directly to Anthropic's Messages API using the official ``anthropic``
SDK and a pooled ``httpx.Client``, without ``langchain-anthropic``.

Key protocol rules handled explicitly:
- System messages are hoisted to the top-level ``system`` field.
- Consecutive ``tool`` results are grouped into one ``user`` message with
  ``tool_result`` blocks (Anthropic rejects back-to-back user turns).
- Structured outputs (``json_schema``) use Anthropic's native
  ``output_config={"format": {"type": "json_schema", "schema": ...}}``;
  ``json_object`` raises a clear ``ValueError`` (same contract as before).
- Anthropic's ``usage.input_tokens`` excludes cached tokens; ``prompt_tokens``
  is ``input_tokens + cache_read_input_tokens + cache_creation_input_tokens``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, Optional

import anthropic
import httpx

from tee_gateway.providers.types import (
    ChatRequestOptions,
    ChatResult,
    StreamChunk,
    as_mapping,
    parse_data_uri,
)

# Anthropic's request-level automatic prompt caching (5-minute TTL; 1.25x
# writes, 0.025x-0.1x reads). Caller-supplied block-level cache_control is
# stripped before reaching this adapter so 1-hour (2x) writes cannot occur.
ANTHROPIC_CACHE_CONTROL: dict[str, str] = {"type": "ephemeral"}


def _int_or_zero(value: Any) -> int:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return int(value)
    return 0


def extract_anthropic_usage(
    raw_usage: Any, *, base: Optional[dict[str, int]] = None
) -> Optional[dict[str, Any]]:
    """Extract normalized usage from Anthropic's ``Usage`` or ``MessageDeltaUsage``.

    Anthropic's ``input_tokens`` excludes ``cache_read_input_tokens`` and
    ``cache_creation_input_tokens``; we add them back so ``prompt_tokens`` is
    the full input token count (matching OpenAI/xAI/OpenRouter/Gemini).

    During streaming, ``message_start`` carries the initial input/cache counts
    and ``message_delta`` carries cumulative counts (some fields may be None on
    delta if unchanged); passing ``base`` preserves initial values when None.
    """
    m = as_mapping(raw_usage)
    if m is None:
        return None

    def pick(key: str) -> int:
        val = m.get(key)
        if val is not None:
            return _int_or_zero(val)
        if base is not None:
            return base.get(key, 0)
        return 0

    raw_input = pick("input_tokens")
    cache_read = pick("cache_read_input_tokens")
    cache_write = pick("cache_creation_input_tokens")
    if cache_write == 0:
        cc = as_mapping(m.get("cache_creation"))
        if cc is not None:
            cache_write = _int_or_zero(
                cc.get("ephemeral_5m_input_tokens")
            ) + _int_or_zero(cc.get("ephemeral_1h_input_tokens"))
    output_tokens = pick("output_tokens")

    prompt_tokens = raw_input + cache_read + cache_write
    if prompt_tokens == 0 and output_tokens == 0 and m.get("output_tokens") is None:
        return None

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
        "reasoning_tokens": 0,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
    }


def _convert_content_part(part: Any) -> Optional[dict[str, Any]]:
    if isinstance(part, str):
        return {"type": "text", "text": part} if part else None
    if not isinstance(part, dict):
        text = str(part)
        return {"type": "text", "text": text} if text else None

    ptype = part.get("type")
    if ptype == "text":
        text = part.get("text", "") or ""
        return {"type": "text", "text": text} if text else None

    if ptype in ("image_url", "image"):
        if ptype == "image_url":
            img = part.get("image_url")
            url = img.get("url") if isinstance(img, dict) else img
            if url:
                parsed = parse_data_uri(url)
                if parsed:
                    mime, data = parsed
                    return {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime,
                            "data": data,
                        },
                    }
                return {"type": "image", "source": {"type": "url", "url": url}}
            return None
        b64 = part.get("base64")
        if b64:
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": part.get("mime_type") or "image/png",
                    "data": b64,
                },
            }
        url = part.get("url")
        if url:
            return {"type": "image", "source": {"type": "url", "url": url}}
        return None

    if ptype in ("file", "input_file"):
        file_obj = part.get("file") if isinstance(part.get("file"), dict) else part
        file_b64 = part.get("base64") or (
            file_obj.get("base64") if isinstance(file_obj, dict) else None
        )
        file_mime = part.get("mime_type") or (
            file_obj.get("mime_type") if isinstance(file_obj, dict) else None
        )
        file_data = file_obj.get("file_data") if isinstance(file_obj, dict) else None
        if not file_b64 and file_data:
            parsed = parse_data_uri(file_data)
            if parsed:
                file_mime, file_b64 = parsed
            else:
                file_b64 = file_data
        if file_b64:
            return {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": file_mime or "application/pdf",
                    "data": file_b64,
                },
            }
        url = part.get("url") or (
            file_obj.get("url") or file_obj.get("file_url")
            if isinstance(file_obj, dict)
            else None
        )
        if url:
            return {
                "type": "document",
                "source": {"type": "url", "url": url},
            }
        return None

    text = part.get("text", "") or ""
    return {"type": "text", "text": text} if text else None


def _convert_content(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for part in content:
            converted = _convert_content_part(part)
            if converted is not None:
                blocks.append(converted)
        return blocks
    text = str(content)
    return [{"type": "text", "text": text}] if text else []


def _format_anthropic_messages(
    messages: list[dict[str, Any]],
) -> tuple[Optional[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Translate normalized OpenAI messages into Anthropic ``(system, messages)``."""
    system_blocks: list[dict[str, Any]] = []
    out_messages: list[dict[str, Any]] = []

    for msg in messages:
        role = msg["role"]
        content = msg.get("content", "")

        if role == "system":
            system_blocks.extend(_convert_content(content))
            continue

        if role == "tool":
            tool_block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id") or "",
                "content": (
                    content if isinstance(content, str) else json.dumps(content)
                ),
            }
            # Merge consecutive tool results into a single user message.
            if (
                out_messages
                and out_messages[-1]["role"] == "user"
                and isinstance(out_messages[-1]["content"], list)
                and out_messages[-1]["content"]
                and out_messages[-1]["content"][-1].get("type") == "tool_result"
            ):
                out_messages[-1]["content"].append(tool_block)
            else:
                out_messages.append({"role": "user", "content": [tool_block]})
            continue

        if role == "assistant":
            blocks = _convert_content(content)
            for tc in msg.get("tool_calls") or []:
                func = tc.get("function") or {}
                raw_args = func.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args else {}
                    except json.JSONDecodeError:
                        parsed_args = {}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id") or "",
                        "name": func.get("name") or "",
                        "input": parsed_args,
                    }
                )
            out_messages.append(
                {
                    "role": "assistant",
                    "content": blocks if blocks else [{"type": "text", "text": ""}],
                }
            )
            continue

        # user
        blocks = _convert_content(content)
        out_messages.append(
            {
                "role": "user",
                "content": blocks if blocks else [{"type": "text", "text": ""}],
            }
        )

    return (system_blocks or None), out_messages


def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            func = tool["function"]
            entry: dict[str, Any] = {
                "name": func.get("name", ""),
                "input_schema": func.get("parameters")
                or {"type": "object", "properties": {}},
            }
            if func.get("description"):
                entry["description"] = func["description"]
            converted.append(entry)
        else:
            converted.append(tool)
    return converted


def _convert_response_format(rf: dict[str, Any]) -> dict[str, Any]:
    rf_type = rf.get("type", "text")
    if rf_type != "json_schema":
        raise ValueError(
            f"response_format type '{rf_type}' is not natively supported by Anthropic. "
            "Use json_schema with an explicit schema instead."
        )
    schema_obj = rf.get("json_schema") or {}
    schema_def = dict(schema_obj.get("schema") or {})
    # Anthropic's structured-output API requires additionalProperties: false on
    # object schemas when omitted, or accepts valid JSON Schema directly.
    return {
        "format": {
            "type": "json_schema",
            "schema": schema_def,
        }
    }


def build_anthropic_payload(
    messages: list[dict[str, Any]], opts: ChatRequestOptions, *, stream: bool
) -> dict[str, Any]:
    """Build exact kwargs for ``client.messages.create(**payload)``."""
    system, formatted_messages = _format_anthropic_messages(messages)
    payload: dict[str, Any] = {
        "model": opts.cfg.api_name,
        "max_tokens": opts.max_tokens,
        "messages": formatted_messages,
        "stream": stream,
    }
    if system is not None:
        payload["system"] = system
    if opts.temperature is not None:
        payload["temperature"] = opts.temperature
    if opts.tools:
        payload["tools"] = _convert_tools(opts.tools)
    if opts.response_format:
        payload["output_config"] = _convert_response_format(opts.response_format)
    if opts.enable_prompt_cache:
        payload["cache_control"] = ANTHROPIC_CACHE_CONTROL
    return payload


def _make_client(*, api_key: str, http_client: httpx.Client) -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=api_key, http_client=http_client)


def invoke(
    messages: list[dict[str, Any]],
    opts: ChatRequestOptions,
    *,
    api_key: str,
    http_client: httpx.Client,
) -> ChatResult:
    """Run a non-streaming completion against Anthropic's Messages API."""
    client = _make_client(api_key=api_key, http_client=http_client)
    payload = build_anthropic_payload(messages, opts, stream=False)
    response = client.messages.create(**payload)

    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in getattr(response, "content", None) or []:
        btype = getattr(block, "type", None)
        if btype == "text":
            text = getattr(block, "text", "") or ""
            if text:
                text_parts.append(text)
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": getattr(block, "id", "") or "",
                    "type": "function",
                    "function": {
                        "name": getattr(block, "name", "") or "",
                        "arguments": json.dumps(getattr(block, "input", None) or {}),
                    },
                }
            )

    usage = extract_anthropic_usage(getattr(response, "usage", None))
    finish_reason = "tool_calls" if tool_calls else "stop"
    return ChatResult(
        content="".join(text_parts),
        tool_calls=tool_calls,
        usage=usage,
        finish_reason=finish_reason,
    )


def stream(
    messages: list[dict[str, Any]],
    opts: ChatRequestOptions,
    *,
    api_key: str,
    http_client: httpx.Client,
) -> Iterator[StreamChunk]:
    """Stream completion deltas from Anthropic's Messages API."""
    client = _make_client(api_key=api_key, http_client=http_client)
    payload = build_anthropic_payload(messages, opts, stream=True)
    event_stream = client.messages.create(**payload)

    start_usage_raw: dict[str, int] = {}
    tool_idx_by_block: dict[int, int] = {}
    next_tool_idx = 0

    try:
        for event in event_stream:
            etype = getattr(event, "type", None)
            if etype == "message_start":
                msg_obj = getattr(event, "message", None)
                raw_u = as_mapping(getattr(msg_obj, "usage", None))
                if raw_u is not None:
                    initial_usage = extract_anthropic_usage(raw_u)
                    if initial_usage is not None:
                        start_usage_raw = {
                            "input_tokens": _int_or_zero(raw_u.get("input_tokens")),
                            "cache_read_input_tokens": initial_usage[
                                "cache_read_tokens"
                            ],
                            "cache_creation_input_tokens": initial_usage[
                                "cache_write_tokens"
                            ],
                            "output_tokens": initial_usage["completion_tokens"],
                        }
                        yield StreamChunk(usage=initial_usage)

            elif etype == "content_block_start":
                block = getattr(event, "content_block", None)
                btype = getattr(block, "type", None)
                if btype == "text":
                    text = getattr(block, "text", "") or ""
                    if text:
                        yield StreamChunk(text=text)
                elif btype == "tool_use":
                    block_index = getattr(event, "index", 0) or 0
                    tc_idx = next_tool_idx
                    next_tool_idx += 1
                    tool_idx_by_block[block_index] = tc_idx
                    parsed_input = getattr(block, "input", None)
                    initial_args = (
                        json.dumps(parsed_input)
                        if isinstance(parsed_input, dict) and parsed_input
                        else ""
                    )
                    yield StreamChunk(
                        tool_call_deltas=[
                            {
                                "index": tc_idx,
                                "id": getattr(block, "id", "") or "",
                                "name": getattr(block, "name", "") or "",
                                "arguments": initial_args,
                            }
                        ]
                    )

            elif etype == "content_block_delta":
                delta = getattr(event, "delta", None)
                dtype = getattr(delta, "type", None)
                if dtype == "text_delta":
                    text = getattr(delta, "text", "") or ""
                    if text:
                        yield StreamChunk(text=text)
                elif dtype == "input_json_delta":
                    block_index = getattr(event, "index", 0) or 0
                    tc_idx = tool_idx_by_block.get(block_index, 0)
                    partial = getattr(delta, "partial_json", "") or ""
                    if partial:
                        yield StreamChunk(
                            tool_call_deltas=[
                                {
                                    "index": tc_idx,
                                    "id": "",
                                    "name": "",
                                    "arguments": partial,
                                }
                            ]
                        )

            elif etype == "message_delta":
                raw_u = getattr(event, "usage", None)
                usage = extract_anthropic_usage(raw_u, base=start_usage_raw)
                delta = getattr(event, "delta", None)
                stop_reason = getattr(delta, "stop_reason", None)
                finish_reason = "tool_calls" if stop_reason == "tool_use" else None
                if usage is not None or finish_reason is not None:
                    yield StreamChunk(usage=usage, finish_reason=finish_reason)
    finally:
        close = getattr(event_stream, "close", None)
        if callable(close):
            close()
