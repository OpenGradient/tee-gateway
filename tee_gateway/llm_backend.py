"""
LLM routing backend for TEE-LLM-Router.

Provides LangChain model instantiation, provider routing, message conversion,
and shared HTTP clients. Replaces src/server.py as the direct LLM backend
called from the Flask/connexion controllers.
"""

import hashlib
import json
import logging
from collections.abc import Mapping
from typing import List, Dict, Optional, Any, Generator
from functools import lru_cache

import httpx
from pydantic import SecretStr
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
    ToolMessage,
    BaseMessage,
)
from langchain_google_genai import ChatGoogleGenerativeAI, Modality
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_xai import ChatXAI

from tee_gateway.config import ProviderConfig
from tee_gateway.model_registry import get_model_config
from tee_gateway.moderation import configure_moderation_client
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

# BytePlus ModelArk OpenAI-compatible endpoint (ap-southeast)
BYTEDANCE_BASE_URL = "https://ark.ap-southeast.bytepluses.com/api/v3"

# Anthropic's request-level prompt caching, 5-minute TTL (the default; the
# 1-hour TTL writes at 2x input and is not priced in the registry).
ANTHROPIC_CACHE_CONTROL: Dict[str, str] = {"type": "ephemeral"}

# OpenRouter's OpenAI-compatible endpoint.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Z.ai Model API OpenAI-compatible endpoint. The full chat URL is
# https://api.z.ai/api/paas/v4/chat/completions; ChatOpenAI appends
# /chat/completions to this base URL. Do not confuse this paid Model API with
# the subscription Coding Plan endpoint at /api/coding/paas/v4.
ZAI_BASE_URL = "https://api.z.ai/api/paas/v4"

# abliteration.ai OpenAI-compatible endpoint; ChatOpenAI appends
# /chat/completions. Streams report usage (incl. reasoning tokens) in a final
# chunk when stream_options.include_usage is set, which stream_usage does.
ABLITERATION_BASE_URL = "https://api.abliteration.ai/v1"

# Moonshot AI (Kimi) international OpenAI-compatible endpoint; ChatOpenAI
# appends /chat/completions. Keys from platform.moonshot.ai only work here —
# the China platform (api.moonshot.cn) issues its own keys.
MOONSHOT_BASE_URL = "https://api.moonshot.ai/v1"

# NEAR AI Cloud's OpenAI-compatible endpoint; ChatOpenAI appends
# /chat/completions. Streams report usage (incl. reasoning tokens) in a final
# chunk when stream_options.include_usage is set, which stream_usage does.
NEARAI_BASE_URL = "https://cloud-api.near.ai/v1"

# Refuseless's OpenAI-compatible endpoint (abliterated open-weight models);
# ChatOpenAI appends /chat/completions.
REFUSELESS_BASE_URL = "https://api.refuseless.com/v1"

# WaveSpeed REST API. Image models are submitted to /{model_id} as async
# predictions and polled at /predictions/{id}/result (see image_generation).
WAVESPEED_BASE_URL = "https://api.wavespeed.ai/api/v3"

# Shared synchronous HTTP clients for each provider.
# Initialized to None; built by set_provider_config() after key injection.
openai_http_client: Optional[httpx.Client] = None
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


def set_provider_config(config: ProviderConfig) -> None:
    """Store the provider config and rebuild HTTP clients. Called once after key injection."""
    global _provider_config, openai_http_client, xai_http_client, bytedance_http_client
    global openrouter_http_client, zai_http_client, wavespeed_http_client
    global abliteration_http_client, moonshot_http_client, nearai_http_client
    global refuseless_http_client

    old_openai = openai_http_client
    old_xai = xai_http_client
    old_bytedance = bytedance_http_client
    old_openrouter = openrouter_http_client
    old_zai = zai_http_client
    old_abliteration = abliteration_http_client
    old_moonshot = moonshot_http_client
    old_nearai = nearai_http_client
    old_refuseless = refuseless_http_client
    old_wavespeed = wavespeed_http_client

    openai_http_client = httpx.Client(
        base_url="https://api.openai.com/v1",
        headers={"Authorization": f"Bearer {config.openai_api_key or ''}"},
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=True,
        follow_redirects=False,
    )
    xai_http_client = httpx.Client(
        base_url="https://api.x.ai/v1",
        headers={"Authorization": f"Bearer {config.xai_api_key or ''}"},
        timeout=_TIMEOUT,
        limits=_LIMITS,
        http2=True,
        follow_redirects=False,
    )
    # HTTP/1.1 only for BytePlus: its ap-southeast edge terminates idle/aged
    # HTTP/2 connections aggressively, and httpcore treats a single EOF on an
    # h2 connection as fatal for *all* streams multiplexed on it ("Server
    # disconnected" RemoteProtocolError), so one drop kills every in-flight
    # ByteDance request at once. HTTP/1.1 confines a dead connection to a
    # single request and its pool detects half-closed sockets before reuse.
    # Other providers stay on h2 — this failure mode is only observed here.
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

    # Web search runs inside the enclave against Exa rather than through any
    # provider's native tool, so its client is built here alongside them.
    configure_exa_client(config.exa_api_key)

    # Prompt moderation reuses the OpenAI key but gets its own client with a
    # much tighter timeout — it runs synchronously in front of every chat call.
    configure_moderation_client(config.openai_api_key)

    get_chat_model_cached.cache_clear()
    _provider_config = config

    if old_openai is not None:
        old_openai.close()
    if old_xai is not None:
        old_xai.close()
    if old_bytedance is not None:
        old_bytedance.close()
    if old_openrouter is not None:
        old_openrouter.close()
    if old_zai is not None:
        old_zai.close()
    if old_abliteration is not None:
        old_abliteration.close()
    if old_moonshot is not None:
        old_moonshot.close()
    if old_nearai is not None:
        old_nearai.close()
    if old_refuseless is not None:
        old_refuseless.close()
    if old_wavespeed is not None:
        old_wavespeed.close()


def get_provider_config() -> Optional[ProviderConfig]:
    return _provider_config


def get_provider_from_model(model: str) -> str:
    """Infer provider from model name. Raises ValueError if model is unknown."""
    cfg = get_model_config(model)
    return cfg.provider


# Providers whose streamed chunks each carry the running usage total so far,
# not that chunk's increment. Summing their chunks counts the prompt once per
# chunk and the output quadratically, so their usage is taken from the latest
# chunk instead.
CUMULATIVE_USAGE_PROVIDERS = frozenset({"x-ai", "refuseless"})


# Providers that route a request to a cache server by a client-supplied key.
# xAI caches automatically, but per server: without ``prompt_cache_key``
# consecutive turns of a conversation can land on different servers and miss
# the cache (docs.x.ai, Prompt caching > Maximizing cache hits).
PROMPT_CACHE_KEY_PROVIDERS = frozenset({"x-ai"})


def conversation_cache_key(messages: list) -> str:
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
        digest.update(
            json.dumps(
                [message.type, message.content], sort_keys=True, default=str
            ).encode()
        )
        if message.type == "human":
            break
    return digest.hexdigest()[:32]


def prompt_cache_kwargs(provider: str, messages: list) -> Dict[str, Any]:
    """Per-request kwargs that enable or route provider prompt caching.

    Passed on chat requests (not single-shot ``/v1/completions``):
    - Anthropic caches only when asked; top-level ``cache_control`` enables
      its 5-minute automatic caching so follow-up turns read prior history at
      the cache-hit rate.
    - xAI caches automatically per server; ``prompt_cache_key`` routes a
      conversation's turns to the same server.
    """
    if provider == "anthropic":
        return {"cache_control": ANTHROPIC_CACHE_CONTROL}
    if provider in PROMPT_CACHE_KEY_PROVIDERS:
        return {"prompt_cache_key": conversation_cache_key(messages)}
    return {}


def non_streaming_invoke_kwargs(provider: str) -> Dict[str, Any]:
    """Kwargs for ``model.invoke()`` when a true non-streaming call is needed.

    Chat models are cached with ``streaming=True`` for the streaming endpoint,
    so ``invoke()`` streams internally and LangChain merges the chunks. The
    providers in ``CUMULATIVE_USAGE_PROVIDERS`` report cumulative usage
    snapshots on every chunk, which that merge sums into inflated token
    counts — force a real non-streaming request so the provider returns one
    authoritative usage object.
    """
    return {"stream": False} if provider in CUMULATIVE_USAGE_PROVIDERS else {}


@lru_cache(maxsize=64)
def get_chat_model_cached(
    model: str,
    temperature: float,
    max_tokens: int,
    force_responses_api: bool = False,
    reasoning_effort: Optional[str] = None,
):
    """Get cached chat model instance using the injected ProviderConfig.

    Models are cached by (model, temperature, max_tokens, force_responses_api,
    reasoning_effort) tuple. Cache is cleared by set_provider_config() after
    key injection.

    Web search needs nothing here: it is a plain function tool the gateway binds
    and executes itself (see web_search.py), not a provider feature that has to
    be switched on at construction time.

    When ``force_responses_api`` is True, OpenAI models are constructed against
    the Responses API. The gpt-5.6 family rejects function tools combined with
    its default ``reasoning_effort`` on Chat Completions, so the chat controller
    sets this flag for those models when tools are bound. Ignored by non-OpenAI
    providers.

    ``reasoning_effort`` is the request's own field (see
    ``REASONING_EFFORTS``), translated once per provider rather than per
    model: the OpenAI-compatible providers take it as-is, except ModelArk's
    ``"none"`` (its documented off switch is ``thinking: disabled``) and
    OpenRouter (its ``reasoning`` object). ``None`` sends nothing, leaving the
    provider's default. Anthropic and Google don't translate it yet and ignore
    it. A value the model doesn't support is the provider's 400 to give.
    """
    config = _provider_config
    if config is None:
        raise ValueError("Provider keys have not been initialized yet")

    cfg = get_model_config(model)
    provider = cfg.provider
    api_name = cfg.api_name
    # Models that reject `temperature` outright (HTTP 400) get None, which every
    # langchain-<provider> package treats as "omit the field" rather than
    # "send null". This is provider-agnostic on purpose: the same restriction
    # exists on Anthropic (Opus 4.7+, Fable 5) and OpenAI (GPT-6 Astra).
    effective_temp: Optional[float] = None
    if cfg.supports_temperature:
        effective_temp = (
            cfg.force_temperature if cfg.force_temperature is not None else temperature
        )

    logger.info(f"Creating cached chat model - Provider: {provider}, Model: {api_name}")

    if provider == "google":
        if not config.google_api_key:
            raise ValueError("google_api_key not set in ProviderConfig")

        # Image-generation models return images inline and do not support the
        # thinking budget; ask for both TEXT and IMAGE modalities so the model
        # may caption alongside the generated image. Temperature is omitted the
        # same way as on the text path below.
        if cfg.image_output:
            image_llm = ChatGoogleGenerativeAI(
                model=api_name,
                google_api_key=config.google_api_key,
                **({} if effective_temp is None else {"temperature": effective_temp}),
                max_output_tokens=max_tokens,
                response_modalities=[Modality.TEXT, Modality.IMAGE],
            )
            if effective_temp is None:
                image_llm.temperature = None  # type: ignore[assignment]
            return image_llm

        # Unlike the other langchain-<provider> packages, langchain-google-genai
        # types `temperature` as a plain float (default 0.7) and rejects None at
        # construction. Build without it, then clear it: the field is not
        # re-validated on assignment, and a None temperature is dropped from the
        # outgoing GenerationConfig, so the request carries no temperature.
        google_llm = ChatGoogleGenerativeAI(
            model=api_name,
            google_api_key=config.google_api_key,
            **({} if effective_temp is None else {"temperature": effective_temp}),
            max_output_tokens=max_tokens,
            thinking_budget=cfg.thinking_budget,
            include_thoughts=False if cfg.thinking_budget is not None else None,
        )
        if effective_temp is None:
            google_llm.temperature = None  # type: ignore[assignment]
        return google_llm

    elif provider == "openai":
        if not config.openai_api_key:
            raise ValueError("openai_api_key not set in ProviderConfig")

        if openai_http_client is None:
            raise RuntimeError("OpenAI HTTP client has not been initialized")

        # Switch to the Responses API when the caller forced it because this
        # model rejects function tools + its default reasoning_effort on Chat
        # Completions (gpt-5.6 family).
        openai_kwargs: dict[str, Any] = {}
        if reasoning_effort is not None:
            openai_kwargs["reasoning_effort"] = reasoning_effort
        if force_responses_api:
            openai_kwargs["use_responses_api"] = True
            openai_kwargs["output_version"] = "responses/v1"

        return ChatOpenAI(
            model=api_name,
            temperature=effective_temp,
            max_tokens=max_tokens,
            http_client=openai_http_client,
            api_key=SecretStr(config.openai_api_key),
            streaming=True,
            stream_usage=True,
            # OpenAI retains request/response logs when `store` is unset (the
            # Responses API defaults it to true). Explicitly opt out so
            # prompts never persist outside the enclave.
            store=False,
            **openai_kwargs,
        )  # type: ignore [call-arg]

    elif provider == "anthropic":
        if not config.anthropic_api_key:
            raise ValueError("anthropic_api_key not set in ProviderConfig")

        return ChatAnthropic(
            model=api_name,
            api_key=SecretStr(config.anthropic_api_key),
            temperature=effective_temp,
            max_tokens=max_tokens,
            timeout=READ_TIMEOUT,
            streaming=True,
            stream_usage=True,
        )  # type: ignore [call-arg]

    elif provider == "x-ai":
        if not config.xai_api_key:
            raise ValueError("xai_api_key not set in ProviderConfig")

        if xai_http_client is None:
            raise RuntimeError("XAI HTTP client has not been initialized")

        return ChatXAI(
            model=api_name,
            api_key=SecretStr(config.xai_api_key),
            temperature=effective_temp,
            max_tokens=max_tokens,
            http_client=xai_http_client,
            reasoning_effort=reasoning_effort,
            streaming=True,
            stream_usage=True,
        )

    elif provider == "bytedance":
        if not config.bytedance_api_key:
            raise ValueError("bytedance_api_key not set in ProviderConfig")

        if bytedance_http_client is None:
            raise RuntimeError("ByteDance HTTP client has not been initialized")

        return ChatOpenAI(
            model=api_name,
            temperature=effective_temp,
            max_tokens=max_tokens,
            http_client=bytedance_http_client,
            api_key=SecretStr(config.bytedance_api_key),
            base_url=BYTEDANCE_BASE_URL,
            # ModelArk rejects reasoning_effort alongside thinking: disabled,
            # so "none" is sent as the switch alone.
            reasoning_effort=(reasoning_effort if reasoning_effort != "none" else None),
            extra_body=(
                {"thinking": {"type": "disabled"}}
                if reasoning_effort == "none"
                else None
            ),
            streaming=True,
            stream_usage=True,
        )  # type: ignore [call-arg]

    elif provider == "openrouter":
        if not config.openrouter_api_key:
            raise ValueError("openrouter_api_key not set in ProviderConfig")

        if openrouter_http_client is None:
            raise RuntimeError("OpenRouter HTTP client has not been initialized")

        return ChatOpenAI(
            model=api_name,
            temperature=effective_temp,
            max_tokens=max_tokens,
            http_client=openrouter_http_client,
            api_key=SecretStr(config.openrouter_api_key),
            base_url=OPENROUTER_BASE_URL,
            extra_body={
                "provider": (
                    {"order": [cfg.openrouter_provider], "allow_fallbacks": False}
                    if cfg.openrouter_provider
                    else {"sort": "price"}
                ),
                **(
                    {"reasoning": {"effort": reasoning_effort}}
                    if reasoning_effort is not None
                    else {}
                ),
            },
            streaming=True,
            stream_usage=True,
        )  # type: ignore [call-arg]

    elif provider == "zai":
        if not config.zai_api_key:
            raise ValueError("zai_api_key not set in ProviderConfig")

        if zai_http_client is None:
            raise RuntimeError("Z.ai HTTP client has not been initialized")

        return ChatOpenAI(
            model=api_name,
            temperature=effective_temp,
            max_tokens=max_tokens,
            http_client=zai_http_client,
            api_key=SecretStr(config.zai_api_key),
            base_url=ZAI_BASE_URL,
            reasoning_effort=reasoning_effort,
            streaming=True,
            stream_usage=True,
        )  # type: ignore [call-arg]

    elif provider == "abliteration":
        if not config.abliteration_api_key:
            raise ValueError("abliteration_api_key not set in ProviderConfig")

        if abliteration_http_client is None:
            raise RuntimeError("abliteration.ai HTTP client has not been initialized")

        return ChatOpenAI(
            model=api_name,
            temperature=effective_temp,
            max_tokens=max_tokens,
            http_client=abliteration_http_client,
            api_key=SecretStr(config.abliteration_api_key),
            base_url=ABLITERATION_BASE_URL,
            reasoning_effort=reasoning_effort,
            streaming=True,
            stream_usage=True,
        )  # type: ignore [call-arg]

    elif provider == "moonshot":
        if not config.moonshot_api_key:
            raise ValueError("moonshot_api_key not set in ProviderConfig")

        if moonshot_http_client is None:
            raise RuntimeError("Moonshot HTTP client has not been initialized")

        return ChatOpenAI(
            model=api_name,
            temperature=effective_temp,
            max_tokens=max_tokens,
            http_client=moonshot_http_client,
            api_key=SecretStr(config.moonshot_api_key),
            base_url=MOONSHOT_BASE_URL,
            reasoning_effort=(
                _MOONSHOT_REASONING_EFFORT.get(reasoning_effort, reasoning_effort)
                if reasoning_effort is not None
                else None
            ),
            streaming=True,
            stream_usage=True,
        )  # type: ignore [call-arg]

    elif provider == "nearai":
        if not config.nearai_api_key:
            raise ValueError("nearai_api_key not set in ProviderConfig")

        if nearai_http_client is None:
            raise RuntimeError("NEAR AI HTTP client has not been initialized")

        return ChatOpenAI(
            model=api_name,
            temperature=effective_temp,
            max_tokens=max_tokens,
            http_client=nearai_http_client,
            api_key=SecretStr(config.nearai_api_key),
            base_url=NEARAI_BASE_URL,
            reasoning_effort=(
                _NEARAI_REASONING_EFFORT.get(reasoning_effort, reasoning_effort)
                if reasoning_effort is not None
                else None
            ),
            streaming=True,
            stream_usage=True,
        )  # type: ignore [call-arg]

    elif provider == "refuseless":
        if not config.refuseless_api_key:
            raise ValueError("refuseless_api_key not set in ProviderConfig")

        if refuseless_http_client is None:
            raise RuntimeError("Refuseless HTTP client has not been initialized")

        return ChatOpenAI(
            model=api_name,
            temperature=effective_temp,
            max_tokens=max_tokens,
            http_client=refuseless_http_client,
            api_key=SecretStr(config.refuseless_api_key),
            base_url=REFUSELESS_BASE_URL,
            reasoning_effort=(
                _refuseless_effort(api_name).get(reasoning_effort, reasoning_effort)
                if reasoning_effort is not None
                else None
            ),
            streaming=True,
            stream_usage=True,
        )  # type: ignore [call-arg]

    else:
        raise ValueError(f"Unsupported provider: {provider}")


# Values a request's ``reasoning_effort`` may take, lowest first: off, then
# three levels. Deliberately OpenAI's standard names, which every provider we
# translate for accepts as-is; finer levels some providers offer (minimal,
# xhigh, max) are not exposed. Which of the four a given model supports is the
# provider's call, not a list kept here (DeepSeek V4, for one, rounds low and
# medium up to high).
REASONING_EFFORTS = ("none", "low", "medium", "high")

# Kimi K3-series models always think and take only low, high and max (default
# max), so the two values Moonshot has no level for map to the nearest one:
# "none" to its lowest, "medium" up to "high". low and high pass through.
_MOONSHOT_REASONING_EFFORT: dict[str, str] = {"none": "low", "medium": "high"}

_NEARAI_REASONING_EFFORT: dict[str, str] = {"medium": "high"}


def _refuseless_effort(api_name: str) -> dict[str, str]:
    """The reasoning_effort translation for a Refuseless model."""
    if api_name.startswith("kimi-"):
        return _MOONSHOT_REASONING_EFFORT
    return _NEARAI_REASONING_EFFORT


def validate_reasoning_effort(value: Any) -> None:
    """Raise ``ValueError`` unless ``value`` is absent or a known effort."""
    if value is None:
        return
    if not isinstance(value, str) or value not in REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported reasoning_effort {value!r}; "
            f"supported: {', '.join(REASONING_EFFORTS)}"
        )


def _parse_data_uri(uri: str) -> Optional[tuple[str, str]]:
    """Parse a ``data:<mime>;base64,<data>`` URI into ``(mime_type, base64_data)``.

    Returns ``None`` if the string is not a base64 data URI.
    """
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


def _convert_content_part(part: Any) -> Optional[Dict[str, Any]]:
    """Convert one OpenAI-format content part into a LangChain v1 standard content
    block (``text`` / ``image`` / ``file``).

    The standard blocks (``langchain_core.messages.content``) are translated into
    each provider's native API by the respective ``langchain-<provider>`` package,
    so a single representation works for Anthropic, OpenAI, Gemini and xAI. Returns
    ``None`` for empty or unrecognized parts.
    """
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
            # Already-standard image block carrying base64 directly.
            if part.get("base64"):
                block: Dict[str, Any] = {"type": "image", "base64": part["base64"]}
                if part.get("mime_type"):
                    block["mime_type"] = part["mime_type"]
                return block
            return None
        parsed = _parse_data_uri(url)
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
            parsed_file = _parse_data_uri(file_data)
            if parsed_file:
                file_mime, file_b64 = parsed_file
            else:
                file_mime = part.get("mime_type") or file_obj.get("mime_type")
                file_b64 = file_data
            block = {"type": "file", "base64": file_b64}
            if file_mime:
                block["mime_type"] = file_mime
            # OpenAI requires a filename for file uploads; carry it through so
            # langchain-openai doesn't substitute a placeholder.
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

    # Unknown part type: best-effort text extraction.
    text = part.get("text", "") or ""
    return {"type": "text", "text": text} if text else None


def canonical_user_content(content: Any) -> Any:
    """Canonicalize user-message content for request hashing.

    Plain-string content is returned unchanged. For multimodal content (a list of
    parts), text is kept verbatim and each attachment is reduced to its type and
    filename — the inline bytes are dropped, never hashed, so the signed request
    stays small. The attachment bytes still travel inside the encrypted transport;
    the request hash just commits to which files were sent.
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
        # Attachment: commit only to its type and filename, never the bytes.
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
    """Pass OpenAI content parts through to LangChain mostly unchanged.

    Text and image parts already convert correctly to every provider's native
    API in their OpenAI form, so they are forwarded as-is. Only ``file`` /
    ``input_file`` parts are rewritten into LangChain standard file blocks: the
    raw OpenAI ``{"type": "file", "file": {...}}`` shape is passed straight
    through to providers like Anthropic, which expect a ``document`` block and
    would otherwise reject it. Primitive (non-dict) parts are wrapped as text.
    """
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
    """Return the LangChain capability profile for a model (``image_inputs``,
    ``pdf_inputs``, ...), or ``{}`` when the model has no profile data.

    Reads the public ``.profile`` attribute of the instantiated chat model, which
    each ``langchain-<provider>`` package populates from maintained model data.
    """
    try:
        chat = get_chat_model_cached(model, 0.0, 16)
        return getattr(chat, "profile", None) or {}
    except Exception:
        return {}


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

    Fails *open*: a modality is only rejected when the model's profile explicitly
    marks it unsupported, so models without profile data are never wrongly blocked
    (the provider would still reject a truly unsupported combination). Raises
    ``AttachmentValidationError``.
    """
    # Fast path: if the request contains no multimodal parts, skip model lookup.
    for part in _iter_content_parts(messages):
        if part.get("type") in ("image_url", "image", "file", "input_file"):
            break
    else:
        return

    caps = get_model_capabilities(model)
    image_supported = caps.get("image_inputs")
    pdf_supported = caps.get("pdf_inputs")

    if image_supported is not False and pdf_supported is not False:
        return  # model accepts every modality; nothing to gate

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


def convert_messages(messages: list) -> List[Any]:
    """Convert OpenAI-format message objects or dicts to LangChain message objects."""
    langchain_messages: List[BaseMessage] = []

    for msg in messages:
        # Support both OpenAPI model objects and plain dicts
        if isinstance(msg, dict):
            role = msg.get("role", "").lower()
            content = msg.get("content", "")
            if content is None:
                content = ""
            tool_calls = msg.get("tool_calls")
            tool_call_id = msg.get("tool_call_id")
            name = msg.get("name")
        else:
            role = getattr(msg, "role", "").lower()
            content = getattr(msg, "content", "")
            if content is None:
                content = ""
            tool_calls = getattr(msg, "tool_calls", None)
            tool_call_id = getattr(msg, "tool_call_id", None)
            name = getattr(msg, "name", None)

        content = _strip_cache_control(content)

        if role == "system":
            langchain_messages.append(SystemMessage(content=content))

        elif role == "user":
            # content may be a string or a list of multimodal content parts
            # (text / image / file). Pass parts through as-is (file parts are
            # normalized to standard LangChain blocks) so the providers handle
            # the native conversion.
            if isinstance(content, list):
                content = _normalize_user_content_parts(content)
            langchain_messages.append(HumanMessage(content=content))

        elif role == "assistant":
            if tool_calls:
                langchain_tool_calls = []
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        func = tc.get("function", {})
                        args = func.get("arguments", "{}")
                        tc_id = tc.get("id", "")
                        func_name = func.get("name", "")
                    else:
                        func = getattr(tc, "function", None)
                        args = func.arguments if func else "{}"
                        tc_id = getattr(tc, "id", "")
                        func_name = func.name if func else ""

                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}

                    langchain_tool_calls.append(
                        {
                            "name": func_name,
                            "args": args,
                            "id": tc_id,
                            "type": "function",
                        }
                    )

                langchain_messages.append(
                    AIMessage(
                        content=content,
                        tool_calls=langchain_tool_calls,
                    )
                )
            else:
                langchain_messages.append(AIMessage(content=content))

        elif role == "tool":
            langchain_messages.append(
                ToolMessage(
                    content=content,
                    tool_call_id=tool_call_id or "",
                    name=name or "",
                )
            )

        elif role == "function":
            # Legacy function role: treat as tool message
            langchain_messages.append(
                ToolMessage(
                    content=content,
                    tool_call_id="",
                    name=name or "",
                )
            )

    return langchain_messages


def _as_mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        return dumped if isinstance(dumped, Mapping) else None
    return None


def extract_usage(response) -> Optional[Dict[str, int]]:
    """Extract normalized usage from LangChain or raw provider metadata.

    LangChain normally exposes ``usage_metadata`` using input/output token
    names. OpenAI-compatible providers such as xAI can instead leave the raw
    ``token_usage`` object in ``response_metadata``. Supporting both shapes
    prevents a successful inference from losing its billing data.
    """
    usage_metadata = _as_mapping(getattr(response, "usage_metadata", None))
    response_metadata = _as_mapping(getattr(response, "response_metadata", None))
    raw_usage = (
        _as_mapping(
            response_metadata.get("token_usage") or response_metadata.get("usage")
        )
        if response_metadata is not None
        else None
    )
    metadata = usage_metadata if usage_metadata is not None else raw_usage

    if metadata is None:
        return None

    input_tokens = metadata.get("input_tokens", metadata.get("prompt_tokens"))
    output_tokens = metadata.get("output_tokens", metadata.get("completion_tokens"))
    total_tokens = metadata.get("total_tokens")
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None

    prompt_tokens = int(input_tokens or 0)
    completion_tokens = int(output_tokens or 0)
    total = int(
        total_tokens if total_tokens is not None else prompt_tokens + completion_tokens
    )

    reasoning_tokens = 0
    for details_key in ("output_token_details", "output_tokens_details"):
        details = _as_mapping(metadata.get(details_key))
        if details is not None:
            reasoning_tokens = int(
                details.get("reasoning", details.get("reasoning_tokens", 0)) or 0
            )
            break
    if reasoning_tokens == 0:
        details = _as_mapping(metadata.get("completion_tokens_details"))
        if details is not None:
            reasoning_tokens = int(details.get("reasoning_tokens", 0) or 0)

    cache_read_tokens, cache_write_tokens = _cache_token_counts(metadata)
    # langchain-openai builds usage_metadata.input_token_details from
    # cached_tokens only and drops OpenRouter/OpenAI's cache_write_tokens.
    # Recover it from the raw response_metadata token_usage when present.
    if usage_metadata is not None and raw_usage is not None and cache_write_tokens == 0:
        _, raw_cache_write = _cache_token_counts(raw_usage)
        if raw_cache_write > 0:
            cache_write_tokens = raw_cache_write

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total,
        "reasoning_tokens": reasoning_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
    }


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


# langchain's names for prompt-cache writes in ``input_token_details``:
# langchain-anthropic reports Anthropic's ``cache_creation_input_tokens`` as
# ``cache_creation``, or splits it by TTL into the two ephemeral keys (and then
# zeroes ``cache_creation``, so summing all three never double counts).
_CACHE_WRITE_DETAIL_KEYS = (
    "cache_creation",
    "ephemeral_5m_input_tokens",
    "ephemeral_1h_input_tokens",
)


def _cache_token_counts(metadata: Mapping[str, Any]) -> tuple[int, int]:
    """Input tokens served from, and written to, the provider's prompt cache.

    Both are subsets of the prompt token count, which every provider package
    reports including them. Read from langchain's ``input_token_details``
    (``cache_read`` for OpenAI-compatible providers, Anthropic and Gemini) or,
    for a raw OpenAI-style usage object, ``prompt_tokens_details``
    (``cached_tokens``; OpenRouter adds ``cache_write_tokens``) and the
    Responses API's ``input_tokens_details``.
    """

    def count(details: Mapping[str, Any], *keys: str) -> int:
        total = 0
        for key in keys:
            value = details.get(key)
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value > 0
            ):
                total += int(value)
        return total

    details = _as_mapping(metadata.get("input_token_details"))
    if details is not None:
        return count(details, "cache_read"), count(details, *_CACHE_WRITE_DETAIL_KEYS)
    for details_key in ("prompt_tokens_details", "input_tokens_details"):
        details = _as_mapping(metadata.get(details_key))
        if details is not None:
            return (
                count(details, "cached_tokens"),
                count(details, "cache_write_tokens"),
            )
    return 0, 0


# Web search is not a provider feature here — the gateway serves it as its own
# Exa-backed endpoint (/v1/web_search, see web_search.py) that the client's tool
# loop calls, billed at one flat per-search rate.
