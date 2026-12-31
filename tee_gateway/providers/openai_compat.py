"""Direct OpenAI-compatible provider adapter (``openai`` SDK).

Serves OpenAI and the 8 OpenAI-compatible providers (xAI, BytePlus ModelArk,
OpenRouter, Z.ai, abliteration.ai, Moonshot, NEAR AI, Refuseless) directly
over the pooled ``httpx.Client`` instances without LangChain in the middle.

Reading the raw OpenAI-SDK response preserves billing fields that
``langchain-openai`` drops:
- ``prompt_tokens_details.cache_write_tokens`` (OpenRouter & OpenAI GPT-5.6+)
- ``usage.cost`` on OpenRouter (exact USD charged to our OpenRouter account)
- ``usage.cost_in_usd_ticks`` on xAI (exact USD in 10^-10 USD ticks)
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

import httpx
import openai

from tee_gateway.providers.types import (
    ChatRequestOptions,
    ChatResult,
    StreamChunk,
    as_mapping,
)

# 1 USD = 10^10 ticks on xAI's ``usage.cost_in_usd_ticks`` (docs.x.ai/developers/cost-tracking).
_XAI_TICKS_PER_USD = Decimal("10000000000")

# Kimi K3-series models always think and take only low, high and max (default
# max), so the two values Moonshot has no level for map to the nearest one.
_MOONSHOT_REASONING_EFFORT: dict[str, str] = {"none": "low", "medium": "high"}
_NEARAI_REASONING_EFFORT: dict[str, str] = {"medium": "high"}

_O_SERIES_RE = re.compile(r"^o\d")


def _openrouter_effort(api_name: str, effort: str) -> str:
    # Kimi K3.2 Flash always thinks, and OpenRouter rejects "none" for a model
    # whose reasoning is mandatory. "low" is its lowest level.
    if effort == "none" and api_name.startswith("moonshotai/kimi-k3"):
        return "low"
    return effort


def _refuseless_effort(api_name: str) -> dict[str, str]:
    # Kimi K3 and GLM-5.4 always think and take only low, high and max;
    # Refuseless answers any level a model does not list with a 400.
    if api_name.startswith(("kimi-", "glm-")):
        return _MOONSHOT_REASONING_EFFORT
    return _NEARAI_REASONING_EFFORT


def _parse_decimal(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return dec if dec.is_finite() else None


def _count_int(mapping: Any, *keys: str) -> int:
    m = as_mapping(mapping)
    if m is None:
        return 0
    for key in keys:
        val = m.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            return int(val)
    return 0


def extract_openai_usage(raw_usage: Any, *, provider: str) -> Optional[dict[str, Any]]:
    """Extract normalized usage + provider-reported USD cost from raw OpenAI-shape usage.

    Handles both Chat Completions (``prompt_tokens``/``completion_tokens``/
    ``prompt_tokens_details``/``completion_tokens_details``) and Responses API
    (``input_tokens``/``output_tokens``/``input_tokens_details``/
    ``output_tokens_details``).
    """
    m = as_mapping(raw_usage)
    if m is None:
        return None

    is_responses = "input_tokens" in m and "prompt_tokens" not in m
    raw_in = m.get("input_tokens") if is_responses else m.get("prompt_tokens")
    raw_out = m.get("output_tokens") if is_responses else m.get("completion_tokens")
    raw_total = m.get("total_tokens")
    if raw_in is None and raw_out is None and raw_total is None:
        return None

    prompt_tokens = int(raw_in or 0)
    completion_tokens = int(raw_out or 0)

    out_details = m.get(
        "output_tokens_details" if is_responses else "completion_tokens_details"
    )
    reasoning_tokens = _count_int(out_details, "reasoning_tokens", "reasoning")

    # Unlike OpenAI, xAI Chat Completions reports ``completion_tokens``
    # excluding ``reasoning_tokens`` (total_tokens = prompt + completion +
    # reasoning), while billing reasoning tokens at the output rate. Add them
    # so completion_tokens is the total billable output count.
    if provider == "x-ai" and not is_responses and reasoning_tokens > 0:
        completion_tokens += reasoning_tokens

    total_tokens = int(
        raw_total if raw_total is not None else prompt_tokens + completion_tokens
    )

    in_details = m.get(
        "input_tokens_details" if is_responses else "prompt_tokens_details"
    )
    cache_read_tokens = _count_int(in_details, "cached_tokens", "cache_read")
    cache_write_tokens = _count_int(in_details, "cache_write_tokens")

    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
    }

    # Provider-reported exact USD cost (eliminates drift on multi-provider
    # routing, cache discounts, long-context tiers, and retired redirects).
    if provider == "openrouter":
        cost = _parse_decimal(m.get("cost"))
        if cost is not None and cost > 0:
            usage["provider_cost_usd"] = cost
    elif provider == "x-ai":
        ticks = m.get("cost_in_usd_ticks")
        if isinstance(ticks, int) and not isinstance(ticks, bool) and ticks > 0:
            usage["provider_cost_usd"] = Decimal(ticks) / _XAI_TICKS_PER_USD

    return usage


def _format_openai_content_part(part: Any) -> dict[str, Any]:
    if not isinstance(part, dict):
        return {"type": "text", "text": str(part)}
    ptype = part.get("type")
    if ptype == "file":
        # Convert normalized file block back to OpenAI Chat Completions shape.
        if "file" in part and isinstance(part["file"], dict):
            return part
        file_obj: dict[str, Any] = {}
        if part.get("file_id"):
            file_obj["file_id"] = part["file_id"]
        else:
            if part.get("filename"):
                file_obj["filename"] = part["filename"]
            b64 = part.get("base64")
            if b64:
                mime = part.get("mime_type") or "application/pdf"
                file_obj["file_data"] = f"data:{mime};base64,{b64}"
            elif part.get("url"):
                file_obj["file_data"] = part["url"]
        return {"type": "file", "file": file_obj}
    if ptype == "image":
        # Normalized image block -> OpenAI image_url block.
        b64 = part.get("base64")
        url = part.get("url")
        if b64:
            mime = part.get("mime_type") or "image/png"
            return {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            }
        if url:
            return {"type": "image_url", "image_url": {"url": url}}
    return part


def _format_openai_messages(
    messages: list[dict[str, Any]], *, provider: str, api_name: str
) -> list[dict[str, Any]]:
    use_developer_role = provider == "openai" and bool(_O_SERIES_RE.match(api_name))
    formatted: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "system" and use_developer_role:
            role = "developer"
        content = msg.get("content", "")
        if isinstance(content, list):
            content = [_format_openai_content_part(p) for p in content]
        out: dict[str, Any] = {"role": role, "content": content}
        if msg.get("tool_calls"):
            out["tool_calls"] = msg["tool_calls"]
        if msg.get("tool_call_id") is not None:
            out["tool_call_id"] = msg["tool_call_id"]
        if msg.get("name"):
            out["name"] = msg["name"]
        formatted.append(out)
    return formatted


def build_chat_payload(
    messages: list[dict[str, Any]], opts: ChatRequestOptions, *, stream: bool
) -> dict[str, Any]:
    """Build the exact kwargs for ``client.chat.completions.create(**payload)``."""
    cfg = opts.cfg
    provider = cfg.provider
    api_name = cfg.api_name

    payload: dict[str, Any] = {
        "model": api_name,
        "messages": _format_openai_messages(
            messages, provider=provider, api_name=api_name
        ),
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}

    # ChatOpenAI sent max_completion_tokens for all non-xAI providers; ChatXAI
    # sent max_tokens. Keep the same wire field per provider.
    if provider == "x-ai":
        payload["max_tokens"] = opts.max_tokens
    else:
        payload["max_completion_tokens"] = opts.max_tokens

    if opts.temperature is not None:
        payload["temperature"] = opts.temperature

    if provider == "openai":
        # OpenAI retains logs when `store` is unset; opt out explicitly so
        # prompts never persist outside the enclave.
        payload["store"] = False

    extra_body: dict[str, Any] = {}
    effort = opts.reasoning_effort
    if provider == "bytedance":
        if effort == "none":
            extra_body["thinking"] = {"type": "disabled"}
        elif effort is not None:
            payload["reasoning_effort"] = effort
    elif provider == "openrouter":
        extra_body["provider"] = (
            {"order": [cfg.openrouter_provider], "allow_fallbacks": False}
            if cfg.openrouter_provider
            else {"sort": "price"}
        )
        # Request exact USD usage accounting (`usage.cost`) in every response.
        extra_body["usage"] = {"include": True}
        if effort is not None:
            extra_body["reasoning"] = {"effort": _openrouter_effort(api_name, effort)}
    elif provider == "moonshot":
        if effort is not None:
            payload["reasoning_effort"] = _MOONSHOT_REASONING_EFFORT.get(effort, effort)
    elif provider == "nearai":
        if effort is not None:
            payload["reasoning_effort"] = _NEARAI_REASONING_EFFORT.get(effort, effort)
    elif provider == "refuseless":
        if effort is not None:
            payload["reasoning_effort"] = _refuseless_effort(api_name).get(
                effort, effort
            )
    else:
        # openai, x-ai, zai, abliteration
        if effort is not None:
            payload["reasoning_effort"] = effort

    # Set only for PROMPT_CACHE_KEY_PROVIDERS (xAI, OpenAI).
    if opts.enable_prompt_cache and opts.prompt_cache_key:
        payload["prompt_cache_key"] = opts.prompt_cache_key

    if opts.tools:
        payload["tools"] = opts.tools

    if opts.response_format:
        payload["response_format"] = opts.response_format

    if extra_body:
        payload["extra_body"] = extra_body

    return payload


def _format_responses_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert normalized OpenAI messages to Responses API ``input`` items."""
    items: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        content = msg.get("content", "")
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.get("tool_call_id") or "",
                    "output": (
                        content if isinstance(content, str) else json.dumps(content)
                    ),
                }
            )
            continue

        if role == "assistant":
            if content:
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": (
                            content if isinstance(content, str) else json.dumps(content)
                        ),
                    }
                )
            for tc in msg.get("tool_calls") or []:
                func = tc.get("function") or {}
                args = func.get("arguments", "{}")
                if not isinstance(args, str):
                    args = json.dumps(args)
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tc.get("id") or "",
                        "name": func.get("name") or "",
                        "arguments": args,
                    }
                )
            continue

        resp_role = "developer" if role == "system" else "user"
        if isinstance(content, str):
            items.append({"role": resp_role, "content": content})
        elif isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for p in content:
                if not isinstance(p, dict):
                    parts.append({"type": "input_text", "text": str(p)})
                    continue
                ptype = p.get("type")
                if ptype == "text":
                    parts.append({"type": "input_text", "text": p.get("text", "")})
                elif ptype == "image_url":
                    img = p.get("image_url")
                    url = img.get("url") if isinstance(img, dict) else img
                    if url:
                        parts.append({"type": "input_image", "image_url": url})
                elif ptype == "image":
                    b64 = p.get("base64")
                    url = p.get("url")
                    if b64:
                        mime = p.get("mime_type") or "image/png"
                        parts.append(
                            {
                                "type": "input_image",
                                "image_url": f"data:{mime};base64,{b64}",
                            }
                        )
                    elif url:
                        parts.append({"type": "input_image", "image_url": url})
                elif ptype == "file":
                    item: dict[str, Any] = {"type": "input_file"}
                    if p.get("file_id"):
                        item["file_id"] = p["file_id"]
                    elif p.get("base64"):
                        mime = p.get("mime_type") or "application/pdf"
                        item["file_data"] = f"data:{mime};base64,{p['base64']}"
                        if p.get("filename"):
                            item["filename"] = p["filename"]
                    elif p.get("url"):
                        item["file_url"] = p["url"]
                    parts.append(item)
            items.append({"role": resp_role, "content": parts})
    return items


def build_responses_payload(
    messages: list[dict[str, Any]], opts: ChatRequestOptions, *, stream: bool
) -> dict[str, Any]:
    """Build kwargs for OpenAI's ``client.responses.create(**payload)``."""
    api_name = opts.cfg.api_name
    payload: dict[str, Any] = {
        "model": api_name,
        "input": _format_responses_input(messages),
        "max_output_tokens": opts.max_tokens,
        "store": False,
        "stream": stream,
    }
    if opts.reasoning_effort is not None:
        payload["reasoning"] = {"effort": opts.reasoning_effort}
    if opts.enable_prompt_cache and opts.prompt_cache_key:
        payload["prompt_cache_key"] = opts.prompt_cache_key

    # gpt-5* models (except chat) reject temperature on Responses API unless
    # reasoning.effort == "none".
    allow_temp = not (
        api_name.startswith("gpt-5")
        and "chat" not in api_name
        and opts.reasoning_effort != "none"
    )
    if opts.temperature is not None and allow_temp:
        payload["temperature"] = opts.temperature

    if opts.tools:
        resp_tools: list[dict[str, Any]] = []
        for tool in opts.tools:
            if tool.get("type") == "function" and isinstance(
                tool.get("function"), dict
            ):
                resp_tools.append({"type": "function", **tool["function"]})
            else:
                resp_tools.append(tool)
        payload["tools"] = resp_tools

    if opts.response_format:
        rf = opts.response_format
        rf_type = rf.get("type")
        if rf_type == "json_object":
            payload["text"] = {"format": {"type": "json_object"}}
        elif rf_type == "json_schema":
            js = rf.get("json_schema") or {}
            fmt: dict[str, Any] = {
                "type": "json_schema",
                "name": js.get("name", "output"),
                "schema": js.get("schema", {}),
            }
            if "strict" in js:
                fmt["strict"] = js["strict"]
            if "description" in js:
                fmt["description"] = js["description"]
            payload["text"] = {"format": fmt}

    return payload


def _make_client(
    *, api_key: str, base_url: Optional[str], http_client: httpx.Client
) -> openai.OpenAI:
    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "http_client": http_client,
    }
    if base_url is not None:
        kwargs["base_url"] = base_url
    return openai.OpenAI(**kwargs)


def invoke(
    messages: list[dict[str, Any]],
    opts: ChatRequestOptions,
    *,
    api_key: str,
    base_url: Optional[str],
    http_client: httpx.Client,
) -> ChatResult:
    """Run a non-streaming completion against an OpenAI-compatible provider."""
    client = _make_client(api_key=api_key, base_url=base_url, http_client=http_client)
    provider = opts.cfg.provider

    if opts.force_responses_api and provider == "openai":
        payload = build_responses_payload(messages, opts, stream=False)
        resp = client.responses.create(**payload)
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for item in getattr(resp, "output", None) or []:
            itype = getattr(item, "type", None)
            if itype == "message":
                for part in getattr(item, "content", None) or []:
                    if getattr(part, "type", None) == "output_text":
                        text = getattr(part, "text", "") or ""
                        if text:
                            text_parts.append(text)
            elif itype == "function_call":
                tool_calls.append(
                    {
                        "id": getattr(item, "call_id", "") or getattr(item, "id", ""),
                        "type": "function",
                        "function": {
                            "name": getattr(item, "name", "") or "",
                            "arguments": getattr(item, "arguments", "") or "{}",
                        },
                    }
                )
        usage = extract_openai_usage(getattr(resp, "usage", None), provider=provider)
        finish_reason = "tool_calls" if tool_calls else "stop"
        return ChatResult(
            content="".join(text_parts),
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish_reason,
        )

    if provider == "x-ai":
        # xAI is always called as a stream, also when the caller asked for a
        # single response: the deltas are gathered into one result here.
        # LangChain's ChatXAI did the same (``streaming=True``). A
        # ``stream=False`` call holds the HTTP/2 connection silent for as long
        # as Grok reasons, and when this adapter replaced LangChain on
        # 2026-12-10, about 2% of non-streaming grok-4.3 requests started
        # failing with ``APIConnectionError: Connection error.`` from xAI,
        # with none in the 30 hours before.
        return _collect_stream(
            stream(
                messages,
                opts,
                api_key=api_key,
                base_url=base_url,
                http_client=http_client,
            )
        )

    payload = build_chat_payload(messages, opts, stream=False)
    completion = client.chat.completions.create(**payload)
    choice = completion.choices[0]
    msg = choice.message
    content = msg.content or ""
    tool_calls = []
    if getattr(msg, "tool_calls", None):
        for tc in msg.tool_calls:
            func = getattr(tc, "function", None)
            if func is None:
                continue
            tool_calls.append(
                {
                    "id": getattr(tc, "id", "") or "",
                    "type": "function",
                    "function": {
                        "name": getattr(func, "name", "") or "",
                        "arguments": getattr(func, "arguments", "") or "{}",
                    },
                }
            )
    usage = extract_openai_usage(getattr(completion, "usage", None), provider=provider)
    finish_reason = "tool_calls" if tool_calls else (choice.finish_reason or "stop")
    return ChatResult(
        content=content,
        tool_calls=tool_calls,
        usage=usage,
        finish_reason=finish_reason,
    )


def _close_stream(stream_obj: Any) -> None:
    close = getattr(stream_obj, "close", None)
    if callable(close):
        close()


def _collect_stream(chunks: Iterator[StreamChunk]) -> ChatResult:
    """Gather a provider stream into the result a non-streaming call returns.

    Text is concatenated; tool-call fragments are joined per ``index`` (the
    first fragment carries the id and name, later ones append arguments);
    usage is the last snapshot, as in the streaming controller.
    """
    text_parts: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    usage: Optional[dict[str, Any]] = None
    finish_reason: Optional[str] = None
    try:
        for chunk in chunks:
            if chunk.text:
                text_parts.append(chunk.text)
            for delta in chunk.tool_call_deltas:
                call = calls.setdefault(
                    delta.get("index", 0),
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if delta.get("id"):
                    call["id"] = delta["id"]
                if delta.get("name"):
                    call["function"]["name"] = delta["name"]
                if delta.get("arguments"):
                    call["function"]["arguments"] += delta["arguments"]
            if chunk.usage is not None:
                usage = chunk.usage
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
    finally:
        _close_stream(chunks)
    tool_calls = [calls[index] for index in sorted(calls)]
    for call in tool_calls:
        if not call["function"]["arguments"]:
            call["function"]["arguments"] = "{}"
    return ChatResult(
        content="".join(text_parts),
        tool_calls=tool_calls,
        usage=usage,
        finish_reason="tool_calls" if tool_calls else (finish_reason or "stop"),
    )


def stream(
    messages: list[dict[str, Any]],
    opts: ChatRequestOptions,
    *,
    api_key: str,
    base_url: Optional[str],
    http_client: httpx.Client,
) -> Iterator[StreamChunk]:
    """Stream completion deltas from an OpenAI-compatible provider."""
    client = _make_client(api_key=api_key, base_url=base_url, http_client=http_client)
    provider = opts.cfg.provider

    if opts.force_responses_api and provider == "openai":
        payload = build_responses_payload(messages, opts, stream=True)
        resp_stream = client.responses.create(**payload)
        call_indices: dict[str, int] = {}
        next_idx = 0
        try:
            for event in resp_stream:
                etype = getattr(event, "type", None)
                if etype == "response.output_text.delta":
                    delta = getattr(event, "delta", "") or ""
                    if delta:
                        yield StreamChunk(text=delta)
                elif etype == "response.output_item.added":
                    item = getattr(event, "item", None)
                    if getattr(item, "type", None) == "function_call":
                        item_id = getattr(item, "id", "") or ""
                        idx = next_idx
                        next_idx += 1
                        if item_id:
                            call_indices[item_id] = idx
                        yield StreamChunk(
                            tool_call_deltas=[
                                {
                                    "index": idx,
                                    "id": getattr(item, "call_id", "") or item_id,
                                    "name": getattr(item, "name", "") or "",
                                    "arguments": "",
                                }
                            ]
                        )
                elif etype == "response.function_call_arguments.delta":
                    item_id = getattr(event, "item_id", "") or ""
                    idx = call_indices.get(item_id, 0)
                    delta = getattr(event, "delta", "") or ""
                    if delta:
                        yield StreamChunk(
                            tool_call_deltas=[
                                {
                                    "index": idx,
                                    "id": "",
                                    "name": "",
                                    "arguments": delta,
                                }
                            ]
                        )
                elif etype == "response.completed":
                    resp_obj = getattr(event, "response", None)
                    usage = extract_openai_usage(
                        getattr(resp_obj, "usage", None), provider=provider
                    )
                    if usage is not None:
                        yield StreamChunk(usage=usage)
        finally:
            _close_stream(resp_stream)
        return

    payload = build_chat_payload(messages, opts, stream=True)
    chunk_stream = client.chat.completions.create(**payload)
    try:
        for chunk in chunk_stream:
            text = ""
            tc_deltas: list[dict[str, Any]] = []
            finish_reason: Optional[str] = None
            choices = getattr(chunk, "choices", None) or []
            if choices:
                choice = choices[0]
                finish_reason = getattr(choice, "finish_reason", None)
                delta_obj = getattr(choice, "delta", None)
                if delta_obj is not None:
                    text = getattr(delta_obj, "content", None) or ""
                    for tc in getattr(delta_obj, "tool_calls", None) or []:
                        func = getattr(tc, "function", None)
                        tc_deltas.append(
                            {
                                "index": getattr(tc, "index", 0) or 0,
                                "id": getattr(tc, "id", None) or "",
                                "name": (getattr(func, "name", None) or "")
                                if func is not None
                                else "",
                                "arguments": (getattr(func, "arguments", None) or "")
                                if func is not None
                                else "",
                            }
                        )
            usage = extract_openai_usage(
                getattr(chunk, "usage", None), provider=provider
            )
            if text or tc_deltas or usage is not None or finish_reason:
                yield StreamChunk(
                    text=text,
                    tool_call_deltas=tc_deltas,
                    usage=usage,
                    finish_reason=finish_reason,
                )
    finally:
        _close_stream(chunk_stream)
