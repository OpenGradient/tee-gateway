"""Direct Google Gemini provider adapter (``google-genai`` SDK).

Speaks directly to ``google.genai.Client`` without ``langchain-google-genai``.
Handles both standard Gemini text/multimodal/tool/structured-output calls and
Gemini inline-image models (``cfg.image_output=True``) cleanly in one place.
"""

from __future__ import annotations

import base64
import json
import uuid
from collections.abc import Iterator
from typing import Any, Optional

from google import genai
from google.genai import types

from tee_gateway.providers.types import (
    ChatRequestOptions,
    ChatResult,
    StreamChunk,
    as_mapping,
    parse_data_uri,
)


def _int_or_zero(value: Any) -> int:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return int(value)
    return 0


def extract_google_usage(raw_usage: Any) -> Optional[dict[str, Any]]:
    """Extract normalized usage from ``GenerateContentResponse.usage_metadata``.

    Google reports ``thoughts_token_count`` separately from
    ``candidates_token_count``. We expose ``completion_tokens =
    candidates_token_count + thoughts_token_count`` and
    ``reasoning_tokens = thoughts_token_count`` so:
    - standard text models bill both candidates and thoughts at ``output_price_usd``;
    - Gemini inline-image models split ``image_tok = completion_tokens - reasoning_tokens``
      at ``image_output_price_usd`` and ``reasoning_tokens`` at ``output_price_usd``.
    """
    m = as_mapping(raw_usage)
    if m is None:
        return None

    prompt_tokens = _int_or_zero(m.get("prompt_token_count"))
    candidates_tokens = _int_or_zero(m.get("candidates_token_count"))
    reasoning_tokens = _int_or_zero(m.get("thoughts_token_count"))
    cache_read_tokens = _int_or_zero(m.get("cached_content_token_count"))
    raw_total = m.get("total_token_count")

    if (
        prompt_tokens == 0
        and candidates_tokens == 0
        and reasoning_tokens == 0
        and raw_total is None
    ):
        return None

    completion_tokens = candidates_tokens + reasoning_tokens
    total_tokens = (
        int(raw_total)
        if isinstance(raw_total, (int, float)) and not isinstance(raw_total, bool)
        else prompt_tokens + completion_tokens
    )

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": 0,
    }


def _convert_part(part: Any) -> Optional[types.Part]:
    if isinstance(part, str):
        return types.Part.from_text(text=part) if part else None
    if not isinstance(part, dict):
        text = str(part)
        return types.Part.from_text(text=text) if text else None

    ptype = part.get("type")
    if ptype == "text":
        text = part.get("text", "") or ""
        return types.Part.from_text(text=text) if text else None

    if ptype in ("image_url", "image"):
        if ptype == "image_url":
            img = part.get("image_url")
            url = img.get("url") if isinstance(img, dict) else img
            if url:
                parsed = parse_data_uri(url)
                if parsed:
                    mime, b64 = parsed
                    return types.Part.from_bytes(
                        data=base64.b64decode(b64), mime_type=mime
                    )
                return types.Part.from_uri(file_uri=url, mime_type="image/jpeg")
            return None
        img_b64 = part.get("base64")
        if img_b64:
            img_mime = part.get("mime_type") or "image/png"
            return types.Part.from_bytes(
                data=base64.b64decode(img_b64), mime_type=img_mime
            )
        url = part.get("url")
        if url:
            return types.Part.from_uri(
                file_uri=url, mime_type=part.get("mime_type") or "image/jpeg"
            )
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
            return types.Part.from_bytes(
                data=base64.b64decode(file_b64),
                mime_type=file_mime or "application/pdf",
            )
        url = part.get("url") or (
            file_obj.get("url") or file_obj.get("file_url")
            if isinstance(file_obj, dict)
            else None
        )
        if url:
            return types.Part.from_uri(
                file_uri=url, mime_type=mime or "application/pdf"
            )
        return None

    text = part.get("text", "") or ""
    return types.Part.from_text(text=text) if text else None


def _convert_content_to_parts(content: Any) -> list[types.Part]:
    if isinstance(content, str):
        return [types.Part.from_text(text=content)] if content else []
    if isinstance(content, list):
        parts: list[types.Part] = []
        for item in content:
            p = _convert_part(item)
            if p is not None:
                parts.append(p)
        return parts
    text = str(content)
    return [types.Part.from_text(text=text)] if text else []


# Gemini 3+ enforces thought_signature validation on replayed functionCall
# parts. Standard OpenAI-format clients (and cross-provider histories) do not
# carry Gemini's encrypted thought_signature, so Google documents this bypass
# sentinel for the first unsigned functionCall part of each model turn.
_SKIP_THOUGHT_SIGNATURE = b"skip_thought_signature_validator"


def _requires_thought_signature(api_name: str) -> bool:
    lower = (api_name or "").strip().lower()
    return not lower.startswith(("gemini-1.", "gemini-2."))


def _extract_tool_call_thought_signature(tc: dict[str, Any]) -> Optional[bytes]:
    """Return a caller-supplied thought_signature bytes value if present."""
    raw: Any = tc.get("thought_signature") or tc.get("thoughtSignature")
    if raw is None:
        extra = tc.get("extra_content")
        if isinstance(extra, dict):
            google_extra = extra.get("google")
            if isinstance(google_extra, dict):
                raw = google_extra.get("thought_signature") or google_extra.get(
                    "thoughtSignature"
                )
    if isinstance(raw, bytes):
        return raw if raw else None
    if isinstance(raw, str) and raw:
        try:
            return base64.b64decode(raw, validate=True)
        except Exception:
            return raw.encode("utf-8")
    return None


def _format_google_contents(
    messages: list[dict[str, Any]],
    *,
    inject_skip_thought_signature: bool = False,
) -> tuple[Optional[types.Content], list[types.Content]]:
    system_parts: list[types.Part] = []
    contents: list[types.Content] = []
    # Map tool_call_id -> function name so tool responses carry the name Gemini expects.
    tool_names_by_id: dict[str, str] = {}

    for msg in messages:
        role = msg["role"]
        content = msg.get("content", "")

        if role == "system":
            system_parts.extend(_convert_content_to_parts(content))
            continue

        if role == "assistant":
            parts = _convert_content_to_parts(content)
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                func = tc.get("function") or {}
                name = func.get("name") or ""
                tc_id = tc.get("id") or ""
                if tc_id and name:
                    tool_names_by_id[tc_id] = name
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
                sig = _extract_tool_call_thought_signature(tc)
                if sig is None and inject_skip_thought_signature and idx == 0:
                    sig = _SKIP_THOUGHT_SIGNATURE
                part_kwargs: dict[str, Any] = {
                    "function_call": types.FunctionCall(
                        id=tc_id or None, name=name, args=parsed_args
                    )
                }
                if sig is not None:
                    part_kwargs["thought_signature"] = sig
                parts.append(types.Part(**part_kwargs))
            if parts:
                contents.append(types.Content(role="model", parts=parts))
            continue

        if role == "tool":
            tc_id = msg.get("tool_call_id") or ""
            name = msg.get("name") or tool_names_by_id.get(tc_id, "") or "tool"
            if isinstance(content, str):
                try:
                    resp_obj = json.loads(content)
                    if not isinstance(resp_obj, dict):
                        resp_obj = {"result": resp_obj}
                except json.JSONDecodeError:
                    resp_obj = {"result": content}
            elif isinstance(content, dict):
                resp_obj = content
            else:
                resp_obj = {"result": content}
            part = types.Part(
                function_response=types.FunctionResponse(
                    id=tc_id or None, name=name, response=resp_obj
                )
            )
            # Parallel tool calls must return all functionResponse parts inside
            # a single user Content turn rather than separate user turns.
            if (
                contents
                and contents[-1].role == "user"
                and contents[-1].parts
                and all(p.function_response is not None for p in contents[-1].parts)
            ):
                contents[-1].parts.append(part)
            else:
                contents.append(types.Content(role="user", parts=[part]))
            continue

        # user
        parts = _convert_content_to_parts(content)
        if not parts:
            parts = [types.Part.from_text(text="")]
        contents.append(types.Content(role="user", parts=parts))

    system_instruction = types.Content(parts=system_parts) if system_parts else None
    return system_instruction, contents


def _convert_tools(tools: list[dict[str, Any]]) -> list[types.Tool]:
    declarations: list[types.FunctionDeclaration] = []
    for tool in tools:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            func = tool["function"]
            decl_kwargs: dict[str, Any] = {
                "name": func.get("name", ""),
                "description": func.get("description") or "",
            }
            params = func.get("parameters")
            if params:
                decl_kwargs["parameters_json_schema"] = params
            declarations.append(types.FunctionDeclaration(**decl_kwargs))
    return [types.Tool(function_declarations=declarations)] if declarations else []


def build_google_request(
    messages: list[dict[str, Any]], opts: ChatRequestOptions
) -> tuple[list[types.Content], types.GenerateContentConfig]:
    """Build ``(contents, config)`` for ``client.models.generate_content(...)``."""
    cfg = opts.cfg
    system_instruction, contents = _format_google_contents(
        messages,
        inject_skip_thought_signature=_requires_thought_signature(cfg.api_name),
    )

    config_kwargs: dict[str, Any] = {}
    if cfg.supports_max_tokens:
        config_kwargs["max_output_tokens"] = opts.max_tokens
    if system_instruction is not None:
        config_kwargs["system_instruction"] = system_instruction
    if opts.temperature is not None:
        config_kwargs["temperature"] = opts.temperature

    if cfg.thinking_budget is not None:
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_budget=cfg.thinking_budget,
            include_thoughts=False,
        )

    if cfg.image_output:
        config_kwargs["response_modalities"] = ["TEXT", "IMAGE"]
        if opts.image_config:
            config_kwargs["image_config"] = types.ImageConfig(**opts.image_config)

    if opts.tools:
        google_tools = _convert_tools(opts.tools)
        if google_tools:
            config_kwargs["tools"] = google_tools

    if opts.response_format:
        rf = opts.response_format
        rf_type = rf.get("type")
        if rf_type == "json_object":
            config_kwargs["response_mime_type"] = "application/json"
        elif rf_type == "json_schema":
            js = rf.get("json_schema") or {}
            config_kwargs["response_mime_type"] = "application/json"
            if js.get("schema"):
                config_kwargs["response_json_schema"] = js["schema"]

    return contents, types.GenerateContentConfig(**config_kwargs)


def _extract_parts(
    response: Any,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Extract visible text, inline data-URI images, and tool calls from a response."""
    text_parts: list[str] = []
    images: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return "", images, tool_calls

    content = getattr(candidates[0], "content", None)
    for part in getattr(content, "parts", None) or []:
        if getattr(part, "thought", False):
            continue
        text = getattr(part, "text", None)
        if text:
            text_parts.append(text)
        inline = getattr(part, "inline_data", None)
        if inline is not None:
            raw_bytes = getattr(inline, "data", None)
            if raw_bytes:
                mime = getattr(inline, "mime_type", None) or "image/png"
                b64 = (
                    base64.b64encode(raw_bytes).decode("ascii")
                    if isinstance(raw_bytes, (bytes, bytearray))
                    else str(raw_bytes)
                )
                images.append(f"data:{mime};base64,{b64}")
        fc = getattr(part, "function_call", None)
        if fc is not None and getattr(fc, "name", None):
            tc_id = getattr(fc, "id", None) or f"call_{uuid.uuid4().hex[:12]}"
            args = getattr(fc, "args", None) or {}
            tool_calls.append(
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {
                        "name": fc.name,
                        "arguments": json.dumps(args),
                    },
                }
            )

    return "".join(text_parts), images, tool_calls


def _make_client(*, api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def invoke(
    messages: list[dict[str, Any]],
    opts: ChatRequestOptions,
    *,
    api_key: str,
) -> ChatResult:
    """Run a non-streaming completion against Google Gemini."""
    client = _make_client(api_key=api_key)
    contents, config = build_google_request(messages, opts)
    response = client.models.generate_content(
        model=opts.cfg.api_name,
        contents=contents,
        config=config,
    )
    text, images, tool_calls = _extract_parts(response)
    usage = extract_google_usage(getattr(response, "usage_metadata", None))
    finish_reason = "tool_calls" if tool_calls else "stop"
    return ChatResult(
        content=text,
        images=images,
        tool_calls=tool_calls,
        usage=usage,
        finish_reason=finish_reason,
    )


def stream(
    messages: list[dict[str, Any]],
    opts: ChatRequestOptions,
    *,
    api_key: str,
) -> Iterator[StreamChunk]:
    """Stream completion deltas from Google Gemini.

    Gemini inline-image models (``cfg.image_output=True``) produce a single
    image rather than a token stream, so they use ``generate_content`` once
    and emit one chunk carrying the caption, image(s), and usage.
    """
    if opts.cfg.image_output:
        result = invoke(messages, opts, api_key=api_key)
        tc_deltas = [
            {
                "index": idx,
                "id": tc["id"],
                "name": tc["function"]["name"],
                "arguments": tc["function"]["arguments"],
            }
            for idx, tc in enumerate(result.tool_calls)
        ]
        yield StreamChunk(
            text=result.content,
            images=result.images,
            tool_call_deltas=tc_deltas,
            usage=result.usage,
            finish_reason=result.finish_reason,
        )
        return

    client = _make_client(api_key=api_key)
    contents, config = build_google_request(messages, opts)
    next_tool_idx = 0

    stream_iter = client.models.generate_content_stream(
        model=opts.cfg.api_name,
        contents=contents,
        config=config,
    )
    try:
        for chunk in stream_iter:
            text, images, tool_calls = _extract_parts(chunk)
            tc_deltas = []
            for tc in tool_calls:
                tc_deltas.append(
                    {
                        "index": next_tool_idx,
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    }
                )
                next_tool_idx += 1
            usage = extract_google_usage(getattr(chunk, "usage_metadata", None))
            if text or images or tc_deltas or usage is not None:
                yield StreamChunk(
                    text=text,
                    images=images,
                    tool_call_deltas=tc_deltas,
                    usage=usage,
                )
    finally:
        close = getattr(stream_iter, "close", None)
        if callable(close):
            close()
