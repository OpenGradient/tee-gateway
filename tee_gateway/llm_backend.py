"""LLM routing backend for TEE-LLM-Router.

Routes chat and completion requests directly to each provider's official SDK
(``openai``, ``anthropic``, ``google.genai``) over shared pooled
``httpx.Client`` instances — no LangChain translation layer in the middle.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Generator, Iterator
from typing import Any, Dict, List, Optional

import httpx

from tee_gateway.config import ProviderConfig
from tee_gateway.model_registry import get_model_config
from tee_gateway.moderation import configure_moderation_client
from tee_gateway.providers import (
    anthropic_provider,
    google_provider,
    openai_compat,
)
from tee_gateway.providers.anthropic_provider import ANTHROPIC_CACHE_CONTROL
from tee_gateway.providers.types import (
    ChatRequestOptions,
    ChatResult,
    StreamChunk,
    parse_data_uri,
)
from tee_gateway.web_search import configure_exa_client

logger = logging.getLogger(__name__)

# HTTP Client Configuration
READ_TIMEOUT = 180.0

_TIMEOUT = httpx.Timeout(
    timeout=120.0,
    connect=15.0,
    read=READ_TIMEOUT,
    write=60.0,
    pool=30.0,
)

_LIMITS = httpx.Limits(
    max_keepalive_connections=10,
    max_connections=50,
    keepalive_expiry=45.0,
)

# Provider base URLs
OPENAI_BASE_URL = "https://api.openai.com/v1"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
XAI_BASE_URL = "https://api.x.ai/v1"
BYTEDANCE_BASE_URL = "https://ark.ap-southeast.bytepluses.com/api/v3"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
ZAI_BASE_URL = "https://api.z.ai/api/paas/v4"
ABLITERATION_BASE_URL = "https://api.abliteration.ai/v1"
MOONSHOT_BASE_URL = "https://api.moonshot.ai/v1"
NEARAI_BASE_URL = "https://cloud-api.near.ai/v1"
REFUSELESS_BASE_URL = "https://api.refuseless.com/v1"
WAVESPEED_BASE_URL = "https://api.wavespeed.ai/api/v3"

# Shared synchronous HTTP clients for each provider.
# Initialized to None; built by set_provider_config() after key injection.
openai_http_client: Optional[httpx.Client] = None
anthropic_http_client: Optional[httpx.Client] = None
xai_http_client: Optional[httpx.Client] = None
bytedance_http_client: Optional[httpx.Client] = None
openrouter_http_client: Optional[httpx.Client] = None
zai_http_client: Optional[httpx.Client] = None
abliteration_http_client: Optional[httpx.Client] = None
moonshot_http_client: Optional[httpx.Client] = None
nearai_http_client: Optional[httpx.Client] = None
refuseless_http_client: Optional[httpx.Client] = None
wavespeed_http_client: Optional[httpx.Client] = None

_provider_config: Optional[ProviderConfig] = None

__all__ = [
    "ANTHROPIC_CACHE_CONTROL",
    "AttachmentValidationError",
    "ChatRequestOptions",
    "ChatResult",
    "REASONING_EFFORTS",
    "StreamChunk",
    "build_request_options",
    "canonical_user_content",
    "conversation_cache_key",
    "convert_messages",
    "get_model_capabilities",
    "get_provider_config",
    "get_provider_from_model",
    "invoke_chat",
    "openai_usage",
    "set_provider_config",
    "stream_chat",
    "validate_attachments",
    "validate_reasoning_effort",
]


def set_provider_config(config: ProviderConfig) -> None:
    """Store the provider config and rebuild HTTP clients. Called once after key injection."""
    global _provider_config, openai_http_client, anthropic_http_client
    global xai_http_client, bytedance_http_client, openrouter_http_client
    global zai_http_client, wavespeed_http_client, abliteration_http_client
    global moonshot_http_client, nearai_http_client, refuseless_http_client

    old_clients = (
        openai_http_client,
        anthropic_http_client,
        xai_http_client,
        bytedance_http_client,
        openrouter_http_client,
        zai_http_client,
        abliteration_http_client,
        moonshot_http_client,
        nearai_http_client,
        refuseless_http_client,
        wavespeed_http_client,
    )

    openai_http_client = httpx.Client(
        base_url=OPENAI_BASE_URL,
        headers={"Authorization": f"Bearer {config.openai_api_key or ''}"},
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=True,
        follow_redirects=False,
    )
    anthropic_http_client = httpx.Client(
        base_url=ANTHROPIC_BASE_URL,
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=True,
        follow_redirects=False,
    )
    # HTTP/1.1 only for xAI: httpcore multiplexes all concurrent requests on a
    # single HTTP/2 connection per host, so one edge reset/GOAWAY/EOF aborts
    # every in-flight Grok stream at once (seen as bursts of APIConnectionError
    # and missing-cost streams across users). HTTP/1.1 isolates each request to
    # its own connection and detects half-closed sockets before reuse.
    xai_http_client = httpx.Client(
        base_url=XAI_BASE_URL,
        headers={"Authorization": f"Bearer {config.xai_api_key or ''}"},
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=False,
        follow_redirects=False,
    )
    # HTTP/1.1 only for BytePlus: its ap-southeast edge terminates idle/aged
    # HTTP/2 connections aggressively, and httpcore treats a single EOF on an
    # h2 connection as fatal for *all* streams multiplexed on it ("Server
    # disconnected" RemoteProtocolError), so one drop kills every in-flight
    # ByteDance request at once. HTTP/1.1 confines a dead connection to a
    # single request and its pool detects half-closed sockets before reuse.
    bytedance_http_client = httpx.Client(
        base_url=BYTEDANCE_BASE_URL,
        headers={"Authorization": f"Bearer {config.bytedance_api_key or ''}"},
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=False,
        follow_redirects=False,
    )
    openrouter_http_client = httpx.Client(
        base_url=OPENROUTER_BASE_URL,
        headers={"Authorization": f"Bearer {config.openrouter_api_key or ''}"},
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=True,
        follow_redirects=False,
    )
    zai_http_client = httpx.Client(
        base_url=ZAI_BASE_URL,
        headers={"Authorization": f"Bearer {config.zai_api_key or ''}"},
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=True,
        follow_redirects=False,
    )
    abliteration_http_client = httpx.Client(
        base_url=ABLITERATION_BASE_URL,
        headers={"Authorization": f"Bearer {config.abliteration_api_key or ''}"},
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=True,
        follow_redirects=False,
    )
    moonshot_http_client = httpx.Client(
        base_url=MOONSHOT_BASE_URL,
        headers={"Authorization": f"Bearer {config.moonshot_api_key or ''}"},
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=True,
        follow_redirects=False,
    )
    nearai_http_client = httpx.Client(
        base_url=NEARAI_BASE_URL,
        headers={"Authorization": f"Bearer {config.nearai_api_key or ''}"},
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=True,
        follow_redirects=False,
    )
    refuseless_http_client = httpx.Client(
        base_url=REFUSELESS_BASE_URL,
        headers={"Authorization": f"Bearer {config.refuseless_api_key or ''}"},
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=True,
        follow_redirects=False,
    )
    wavespeed_http_client = httpx.Client(
        base_url=WAVESPEED_BASE_URL,
        headers={"Authorization": f"Bearer {config.wavespeed_api_key or ''}"},
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=True,
        follow_redirects=False,
    )

    configure_exa_client(config.exa_api_key)
    configure_moderation_client(config.openai_api_key)

    _provider_config = config

    for old in old_clients:
        if old is not None:
            old.close()


def get_provider_config() -> Optional[ProviderConfig]:
    return _provider_config


def get_provider_from_model(model: str) -> str:
    """Infer provider from model name. Raises ValueError if model is unknown."""
    cfg = get_model_config(model)
    return cfg.provider


# Providers that route a request to a cache server by a client-supplied key.
# xAI caches per server; OpenAI routes by a hash of the prompt prefix combined
# with the key, so without one every conversation sharing a system prompt
# lands on the same servers and overflows them (OpenAI's prompt-caching guide:
# about 15 requests per minute per key). GPT-5.6 and later no longer need the
# key, and it does them no harm.
PROMPT_CACHE_KEY_PROVIDERS = frozenset({"x-ai", "openai"})


def conversation_cache_key(messages: list[dict[str, Any]]) -> str:
    """A key that is the same on every turn of one conversation.

    The gateway sees no conversation id, so the key is a hash of the
    conversation's opening: every message up to and including the first user
    message. A later turn appends to the history and never changes that part,
    so it hashes the same; a different conversation almost always differs
    there. Two conversations that do open identically share a key, which only
    routes them to the same cache server — the cache still matches on content.
    The provider already receives these messages, so the hash discloses
    nothing new.
    """
    digest = hashlib.sha256()
    for message in messages:
        role = message.get("role", "")
        content = message.get("content", "")
        digest.update(json.dumps([role, content], sort_keys=True, default=str).encode())
        if role == "user":
            break
    return digest.hexdigest()[:32]


def build_request_options(
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]] = None,
    response_format: Optional[dict[str, Any]] = None,
    reasoning_effort: Optional[str] = None,
    image_config: Optional[dict[str, Any]] = None,
    force_responses_api: bool = False,
    enable_prompt_cache: bool = True,
) -> ChatRequestOptions:
    """Resolve model registry rules and request parameters into ``ChatRequestOptions``."""
    cfg = get_model_config(model)
    effective_temp: Optional[float]
    if not cfg.supports_temperature:
        effective_temp = None
    elif cfg.force_temperature is not None:
        effective_temp = cfg.force_temperature
    else:
        effective_temp = temperature

    cache_key: Optional[str] = None
    if enable_prompt_cache and cfg.provider in PROMPT_CACHE_KEY_PROVIDERS:
        cache_key = conversation_cache_key(messages)

    return ChatRequestOptions(
        model=model,
        cfg=cfg,
        temperature=effective_temp,
        max_tokens=max_tokens,
        tools=list(tools) if tools else [],
        response_format=response_format,
        reasoning_effort=reasoning_effort,
        image_config=image_config,
        force_responses_api=force_responses_api,
        enable_prompt_cache=enable_prompt_cache,
        prompt_cache_key=cache_key,
    )


def _resolve_openai_compat_transport(
    provider: str, config: ProviderConfig
) -> tuple[str, Optional[str], httpx.Client]:
    """Return ``(api_key, base_url, http_client)`` for an OpenAI-compatible provider."""
    table: dict[
        str, tuple[Optional[str], str, Optional[str], Optional[httpx.Client], str]
    ] = {
        "openai": (
            config.openai_api_key,
            "openai_api_key",
            None,
            openai_http_client,
            "OpenAI",
        ),
        "x-ai": (
            config.xai_api_key,
            "xai_api_key",
            XAI_BASE_URL,
            xai_http_client,
            "XAI",
        ),
        "bytedance": (
            config.bytedance_api_key,
            "bytedance_api_key",
            BYTEDANCE_BASE_URL,
            bytedance_http_client,
            "ByteDance",
        ),
        "openrouter": (
            config.openrouter_api_key,
            "openrouter_api_key",
            OPENROUTER_BASE_URL,
            openrouter_http_client,
            "OpenRouter",
        ),
        "zai": (
            config.zai_api_key,
            "zai_api_key",
            ZAI_BASE_URL,
            zai_http_client,
            "Z.ai",
        ),
        "abliteration": (
            config.abliteration_api_key,
            "abliteration_api_key",
            ABLITERATION_BASE_URL,
            abliteration_http_client,
            "abliteration.ai",
        ),
        "moonshot": (
            config.moonshot_api_key,
            "moonshot_api_key",
            MOONSHOT_BASE_URL,
            moonshot_http_client,
            "Moonshot",
        ),
        "nearai": (
            config.nearai_api_key,
            "nearai_api_key",
            NEARAI_BASE_URL,
            nearai_http_client,
            "NEAR AI",
        ),
        "refuseless": (
            config.refuseless_api_key,
            "refuseless_api_key",
            REFUSELESS_BASE_URL,
            refuseless_http_client,
            "Refuseless",
        ),
    }
    entry = table.get(provider)
    if entry is None:
        raise ValueError(f"Unsupported provider: {provider}")
    api_key, key_name, base_url, http_client, label = entry
    if not api_key:
        raise ValueError(f"{key_name} not set in ProviderConfig")
    if http_client is None:
        raise RuntimeError(f"{label} HTTP client has not been initialized")
    return api_key, base_url, http_client


def _require_provider_config() -> ProviderConfig:
    if _provider_config is None:
        raise RuntimeError(
            "Provider API keys have not been injected yet. "
            "Send keys via POST /v1/keys before making inference requests."
        )
    return _provider_config


def invoke_chat(
    messages: list[dict[str, Any]],
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    tools: Optional[list[dict[str, Any]]] = None,
    response_format: Optional[dict[str, Any]] = None,
    reasoning_effort: Optional[str] = None,
    image_config: Optional[dict[str, Any]] = None,
    force_responses_api: bool = False,
    enable_prompt_cache: bool = True,
) -> ChatResult:
    """Run a non-streaming inference call directly against the model's provider SDK."""
    config = _require_provider_config()
    opts = build_request_options(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=messages,
        tools=tools,
        response_format=response_format,
        reasoning_effort=reasoning_effort,
        image_config=image_config,
        force_responses_api=force_responses_api,
        enable_prompt_cache=enable_prompt_cache,
    )
    provider = opts.cfg.provider

    if provider == "anthropic":
        if not config.anthropic_api_key:
            raise ValueError("anthropic_api_key not set in ProviderConfig")
        if anthropic_http_client is None:
            raise RuntimeError("Anthropic HTTP client has not been initialized")
        return anthropic_provider.invoke(
            messages,
            opts,
            api_key=config.anthropic_api_key,
            http_client=anthropic_http_client,
        )

    if provider == "google":
        if not config.google_api_key:
            raise ValueError("google_api_key not set in ProviderConfig")
        return google_provider.invoke(
            messages,
            opts,
            api_key=config.google_api_key,
        )

    api_key, base_url, http_client = _resolve_openai_compat_transport(provider, config)
    return openai_compat.invoke(
        messages,
        opts,
        api_key=api_key,
        base_url=base_url,
        http_client=http_client,
    )


def stream_chat(
    messages: list[dict[str, Any]],
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    tools: Optional[list[dict[str, Any]]] = None,
    response_format: Optional[dict[str, Any]] = None,
    reasoning_effort: Optional[str] = None,
    image_config: Optional[dict[str, Any]] = None,
    force_responses_api: bool = False,
    enable_prompt_cache: bool = True,
) -> Iterator[StreamChunk]:
    """Stream inference deltas directly from the model's provider SDK."""
    config = _require_provider_config()
    opts = build_request_options(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=messages,
        tools=tools,
        response_format=response_format,
        reasoning_effort=reasoning_effort,
        image_config=image_config,
        force_responses_api=force_responses_api,
        enable_prompt_cache=enable_prompt_cache,
    )
    provider = opts.cfg.provider

    if provider == "anthropic":
        if not config.anthropic_api_key:
            raise ValueError("anthropic_api_key not set in ProviderConfig")
        if anthropic_http_client is None:
            raise RuntimeError("Anthropic HTTP client has not been initialized")
        return anthropic_provider.stream(
            messages,
            opts,
            api_key=config.anthropic_api_key,
            http_client=anthropic_http_client,
        )

    if provider == "google":
        if not config.google_api_key:
            raise ValueError("google_api_key not set in ProviderConfig")
        return google_provider.stream(
            messages,
            opts,
            api_key=config.google_api_key,
        )

    api_key, base_url, http_client = _resolve_openai_compat_transport(provider, config)
    return openai_compat.stream(
        messages,
        opts,
        api_key=api_key,
        base_url=base_url,
        http_client=http_client,
    )


# Values a request's ``reasoning_effort`` may take, lowest first: off, then
# three levels. Deliberately OpenAI's standard names, which every provider we
# translate for accepts as-is; finer levels some providers offer (minimal,
# xhigh, max) are not exposed.
REASONING_EFFORTS = ("none", "low", "medium", "high")


def validate_reasoning_effort(value: Any) -> None:
    """Raise ``ValueError`` unless ``value`` is absent or a known effort."""
    if value is None:
        return
    if not isinstance(value, str) or value not in REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported reasoning_effort {value!r}; "
            f"supported: {', '.join(REASONING_EFFORTS)}"
        )


def _convert_content_part(part: Any) -> Optional[Dict[str, Any]]:
    """Normalize one OpenAI-format content part into a provider-neutral block."""
    if not isinstance(part, dict):
        text = str(part)
        return {"type": "text", "text": text} if text else None

    ptype = part.get("type")

    if ptype == "text":
        text = part.get("text", "") or ""
        return {"type": "text", "text": text} if text else None

    if ptype in ("image_url", "image"):
        image_url = part.get("image_url", part)
        url = image_url.get("url") if isinstance(image_url, dict) else image_url
        if not url:
            if part.get("base64"):
                block: Dict[str, Any] = {"type": "image", "base64": part["base64"]}
                if part.get("mime_type"):
                    block["mime_type"] = part["mime_type"]
                return block
            return None
        parsed = parse_data_uri(url)
        if parsed:
            mime_type, data = parsed
            return {"type": "image", "base64": data, "mime_type": mime_type}
        return {"type": "image", "url": url}

    if ptype in ("file", "input_file"):
        file_obj = part.get("file", part)
        if not isinstance(file_obj, dict):
            file_obj = {}
        file_id = file_obj.get("file_id") or part.get("file_id")
        if file_id:
            return {"type": "file", "file_id": file_id}

        filename = file_obj.get("filename") or part.get("filename")
        file_data = (
            file_obj.get("file_data") or file_obj.get("base64") or part.get("base64")
        )
        if file_data:
            file_mime: Optional[str]
            parsed_file = parse_data_uri(file_data)
            if parsed_file:
                file_mime, file_b64 = parsed_file
            else:
                file_mime = part.get("mime_type") or file_obj.get("mime_type")
                file_b64 = file_data
            block = {"type": "file", "base64": file_b64}
            if file_mime:
                block["mime_type"] = file_mime
            if filename:
                block["filename"] = filename
            return block

        file_url = file_obj.get("file_url") or file_obj.get("url") or part.get("url")
        if file_url:
            block = {"type": "file", "url": file_url}
            if filename:
                block["filename"] = filename
            return block
        return None

    text = part.get("text", "") or ""
    return {"type": "text", "text": text} if text else None


def canonical_user_content(content: Any) -> Any:
    """Canonicalize user-message content for request hashing.

    Plain-string content is returned unchanged. For multimodal content (a list of
    parts), text is kept verbatim and each attachment is reduced to its type and
    filename — the inline bytes are dropped, never hashed, so the signed request
    stays small.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    canonical = []
    for part in content:
        if not isinstance(part, dict):
            canonical.append({"type": "text", "text": str(part)})
            continue
        if part.get("type") == "text":
            canonical.append({"type": "text", "text": part.get("text", "") or ""})
            continue
        entry: Dict[str, Any] = {"type": part.get("type")}
        file_obj = part.get("file")
        filename = (
            file_obj.get("filename") if isinstance(file_obj, dict) else None
        ) or part.get("filename")
        if filename:
            entry["filename"] = filename
        canonical.append(entry)
    return canonical


def _normalize_user_content_parts(content: list) -> list:
    """Normalize multimodal user content parts across providers."""
    normalized: List[Any] = []
    for part in content:
        if isinstance(part, dict):
            if part.get("type") in ("file", "input_file"):
                block = _convert_content_part(part)
                normalized.append(block if block is not None else part)
            else:
                normalized.append(part)
        else:
            normalized.append({"type": "text", "text": str(part)})
    return normalized


class AttachmentValidationError(ValueError):
    """Raised when a request's attachments aren't supported by the target model."""


def get_model_capabilities(model: str) -> Dict[str, Any]:
    """Return attachment capability flags from the model registry.

    ``None`` / absent means unknown and fails open so the provider decides.
    """
    try:
        cfg = get_model_config(model)
    except Exception:
        return {}
    caps: Dict[str, Any] = {}
    if cfg.supports_image_inputs is not None:
        caps["image_inputs"] = cfg.supports_image_inputs
    if cfg.supports_pdf_inputs is not None:
        caps["pdf_inputs"] = cfg.supports_pdf_inputs
    return caps


def _iter_content_parts(messages: list) -> Generator[Dict[str, Any], None, None]:
    for msg in messages:
        content = (
            msg.get("content")
            if isinstance(msg, dict)
            else getattr(msg, "content", None)
        )
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    yield part


def validate_attachments(messages: list, model: str) -> None:
    """Reject attachments the target model can't handle.

    Fails *open*: a modality is only rejected when the model's config explicitly
    marks it unsupported. Raises ``AttachmentValidationError``.
    """
    for part in _iter_content_parts(messages):
        if part.get("type") in ("image_url", "image", "file", "input_file"):
            break
    else:
        return

    caps = get_model_capabilities(model)
    image_supported = caps.get("image_inputs")
    pdf_supported = caps.get("pdf_inputs")

    if image_supported is not False and pdf_supported is not False:
        return

    for part in _iter_content_parts(messages):
        block = _convert_content_part(part)
        if block is None:
            continue
        if block["type"] == "image" and image_supported is False:
            raise AttachmentValidationError(
                f"Model {model!r} does not support image attachments."
            )
        if block["type"] == "file" and pdf_supported is False:
            raise AttachmentValidationError(
                f"Model {model!r} does not support document attachments."
            )


def _strip_cache_control(content: Any) -> Any:
    """Drop caller-supplied ``cache_control`` from message content blocks.

    The gateway owns prompt-caching policy (5-minute automatic caching on
    Anthropic chat requests) and prices only the 5-minute write tier. Letting
    caller blocks carry ``cache_control`` would allow 1-hour writes (2x input)
    to be billed at the 5-minute rate (1.25x) or trigger HTTP 400 errors on
    TTL mismatch or exceeding Anthropic's 4-breakpoint limit.
    """
    if isinstance(content, list):
        return [
            {k: v for k, v in part.items() if k != "cache_control"}
            if isinstance(part, dict) and "cache_control" in part
            else part
            for part in content
        ]
    return content


def convert_messages(messages: list) -> List[Dict[str, Any]]:
    """Normalize OpenAI-format message objects or dicts into plain message dicts.

    Strips caller-supplied ``cache_control`` keys, normalizes ``file`` parts,
    coerces legacy ``function`` role to ``tool``, and keeps tool-call shapes
    consistent for every provider adapter.
    """
    normalized: List[Dict[str, Any]] = []

    for msg in messages:
        if isinstance(msg, dict):
            role = (msg.get("role") or "").lower()
            content = msg.get("content", "")
            if content is None:
                content = ""
            tool_calls = msg.get("tool_calls")
            tool_call_id = msg.get("tool_call_id")
            name = msg.get("name")
        else:
            role = (getattr(msg, "role", "") or "").lower()
            content = getattr(msg, "content", "")
            if content is None:
                content = ""
            tool_calls = getattr(msg, "tool_calls", None)
            tool_call_id = getattr(msg, "tool_call_id", None)
            name = getattr(msg, "name", None)

        content = _strip_cache_control(content)

        if role == "system":
            normalized.append({"role": "system", "content": content})

        elif role == "user":
            if isinstance(content, list):
                content = _normalize_user_content_parts(content)
            normalized.append({"role": "user", "content": content})

        elif role == "assistant":
            entry: Dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                norm_tcs: list[dict[str, Any]] = []
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        func = tc.get("function", {}) or {}
                        args = func.get("arguments", "{}")
                        tc_id = tc.get("id", "") or ""
                        func_name = func.get("name", "") or ""
                    else:
                        func = getattr(tc, "function", None)
                        args = func.arguments if func else "{}"
                        tc_id = getattr(tc, "id", "") or ""
                        func_name = func.name if func else ""

                    if not isinstance(args, str):
                        args = json.dumps(args)
                    norm_tcs.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": func_name, "arguments": args},
                        }
                    )
                entry["tool_calls"] = norm_tcs
            normalized.append(entry)

        elif role == "tool":
            tool_entry: Dict[str, Any] = {
                "role": "tool",
                "content": content,
                "tool_call_id": tool_call_id or "",
            }
            if name:
                tool_entry["name"] = name
            normalized.append(tool_entry)

        elif role == "function":
            normalized.append(
                {
                    "role": "tool",
                    "content": content,
                    "tool_call_id": "",
                    "name": name or "",
                }
            )

    return normalized


def openai_usage(
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> Dict[str, Any]:
    """The ``usage`` block of a chat response, in OpenAI's shape.

    Cached input rides in ``prompt_tokens_details`` as OpenAI reports it
    (``cached_tokens``), with OpenRouter's ``cache_write_tokens`` beside it;
    both are part of ``prompt_tokens``, not added to it. The details object
    is present only when the provider served or wrote any of the prompt from
    its cache, so a response without caching is shaped exactly as before.
    """
    usage: Dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
    if cache_read_tokens > 0 or cache_write_tokens > 0:
        details: Dict[str, int] = {"cached_tokens": cache_read_tokens}
        if cache_write_tokens > 0:
            details["cache_write_tokens"] = cache_write_tokens
        usage["prompt_tokens_details"] = details
    return usage
