"""
Single source of truth for all supported models.

Every model the gateway can route MUST be registered here with pricing.
Unknown models are rejected — there is no fallback.
"""

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum, unique
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class ImageResolutionTier:
    """One selectable output-resolution tier of an ``image_generation`` model.

    Some providers price an image by how many pixels it has (ModelArk bills
    Seedream 5.0 pro at one rate up to 2.61 MP and double above), so the tier a
    request runs at decides both the request shaping and the price. A model
    with tiers lists them in ``ModelConfig.image_resolutions``; the default
    tier's price and size table are mirrored in ``per_image_price_usd`` and
    ``image_aspect_ratios`` so every code path that knows nothing about tiers
    keeps billing and shaping the default correctly.
    """

    # Flat USD price per generated image at this tier.
    per_image_price_usd: Decimal
    # Ratio -> provider value at this tier (same shape as
    # ``ModelConfig.image_aspect_ratios``).
    aspect_ratios: Mapping[str, str]
    # Request params selecting this tier when the caller picks no ratio (for
    # ModelArk the bare ``size`` keyword). Merged after ``image_extra_params``
    # and before the ratio override, so an explicit ratio still wins.
    extra_params: Mapping[str, Any] = field(default_factory=dict)
    # USD per reference image forwarded at this tier, for providers whose
    # input-image charge scales with the output size (WaveSpeed bills Krea 3
    # references at the output's megapixels). ``None`` falls back to
    # ``ModelConfig.per_reference_image_price_usd``.
    per_reference_image_price_usd: Optional[Decimal] = None


@dataclass(frozen=True)
class ModelConfig:
    # "openai" | "anthropic" | "google" | "x-ai" | "bytedance" |
    # "openrouter" | "zai" | "abliteration" | "moonshot" | "nearai" |
    # "refuseless" | "wavespeed"
    provider: str
    api_name: str  # model name sent to provider API
    input_price_usd: Decimal  # USD per token
    output_price_usd: Decimal  # USD per token
    # USD per input token served from the provider's prompt cache, and per
    # input token written to it. Providers discount a cache hit (OpenRouter
    # lists it as ``input_cache_read``) and some charge a premium to write
    # (Anthropic: 1.25x input for the 5-minute cache). ``None`` bills those
    # tokens at ``input_price_usd``, which is what the provider charges for
    # them when it publishes no separate rate. Set only from the provider's
    # published price: a cache-read rate below what the provider bills is
    # under-billed on every cache hit.
    cache_read_price_usd: Optional[Decimal] = None
    cache_write_price_usd: Optional[Decimal] = None
    # Inclusive prompt-token count (counting cached + uncached input) at which
    # a provider's long-context tier kicks in, and the multiplier applied to
    # all token rates (input, cache read/write, output) for that request.
    # Example: xAI doubles all rates at >= 200_000 prompt tokens; Anthropic
    # Claude Haiku 5.5 multiplies all rates by 5x above 100_000 (>= 100_001).
    long_context_threshold: Optional[int] = None
    long_context_multiplier: Optional[Decimal] = None
    force_temperature: Optional[float] = None
    thinking_budget: Optional[int] = None
    # Some models reject `temperature` outright — the API returns 400 if the
    # field is present at all (Anthropic from Opus 4.7 on, OpenAI from GPT-6
    # Astra on). Set False on those; the backend then omits the field entirely
    # instead of sending a value.
    supports_temperature: bool = True
    # Some models reject an output-token cap outright (Gemini Nano Banana 3
    # returns 400 "max_output_tokens is not supported for this model"). Set
    # False on those; the backend then omits the field instead of sending it.
    supports_max_tokens: bool = True
    # Optional attachment capability gates (``None`` fails open so the provider
    # decides; ``False`` rejects unsupported attachments with HTTP 400 upfront).
    supports_image_inputs: Optional[bool] = None
    supports_pdf_inputs: Optional[bool] = None
    # Image-output models (e.g. Gemini "nano banana") return generated images as
    # inline content blocks of a chat response. The backend requests the IMAGE
    # modality and the controller surfaces the image data on the response message.
    image_output: bool = False
    # Image-generation models served via a dedicated OpenAI-compatible
    # ``POST /images/generations`` endpoint (e.g. xAI Grok, ByteDance Seedream)
    # rather than the chat path. These are billed per generated image
    # (``per_image_price_usd``) instead of per token.
    image_generation: bool = False
    # Flat USD price per generated image, for ``image_generation`` models. Token
    # prices are ignored for these models (set to 0 in the registry).
    per_image_price_usd: Optional[Decimal] = None
    # ── /images/generations request shaping (image_generation models only) ──
    # The ``response_format`` to request. ``"b64_json"`` returns inline bytes;
    # ``"url"`` returns a hosted link the gateway fetches and inlines (so the
    # client always receives bytes). ``None`` omits the field for endpoints that
    # don't document it (Z.ai GLM-Image).
    image_response_format: Optional[str] = "b64_json"
    # Whether to send the OpenAI-style ``n`` count. Some endpoints (Z.ai
    # GLM-Image, ByteDance Seedance) don't document it and reject/ignore it.
    image_send_n: bool = True
    # Whether the endpoint accepts reference images for image-to-image editing.
    # Text-to-image-only endpoints reject it. HOW the references are delivered
    # depends on ``image_edit_endpoint`` below.
    image_supports_reference: bool = False
    # Where/how reference images are sent (image_supports_reference models only):
    #   * ``None`` — inline them in the ``image`` field of the JSON
    #     ``/images/generations`` request (a string, or an array for multi-ref
    #     edits). Used by ByteDance Seedream/Seedance.
    #   * a path (e.g. ``"/images/edits"``) — POST multipart/form-data to that
    #     endpoint with each reference uploaded as a repeated ``image[]`` file.
    #     Used by OpenAI gpt-image, whose editing/compositing lives on a separate
    #     endpoint from text-to-image generation.
    image_edit_endpoint: Optional[str] = None
    # WaveSpeed splits a model into separate text-to-image and edit model
    # endpoints (``…/text-to-image`` vs ``…/edit``). When set, a request that
    # carries reference images is submitted to this model path instead of
    # ``api_name``. WaveSpeed provider only.
    image_edit_model: Optional[str] = None
    # Most reference images the endpoint accepts. Providers reject a request
    # over their cap rather than truncating it, so the gateway forwards at most
    # this many (the first ones, in the order the client sent them).
    image_max_references: int = 10
    # Flat USD price per reference image forwarded to the provider, for
    # providers that bill input images on edits. Added on top of the per-output
    # image price; ``None`` means references are not billed.
    per_reference_image_price_usd: Optional[Decimal] = None
    # Static extra params merged verbatim into the request payload (e.g. size,
    # watermark). Keyed by field name; values must be JSON-serializable.
    image_extra_params: Optional[Mapping[str, Any]] = None
    # Optional aspect-ratio choices exposed to callers. Keys are normalized
    # public ``aspect_ratio`` values and values are provider-specific values.
    # Omitted/"auto" requests send no ratio override. Required on any image
    # model: without it, callers get no shape choice at all.
    image_aspect_ratios: Optional[Mapping[str, str]] = None
    # Request field the ratio is sent under — a provider taking explicit pixel
    # dimensions uses "size". ``image_output`` (inline-image chat) models must
    # leave this at the default: it doubles as the field name inside Gemini's
    # ImageConfig, which the chat controller binds the ratio through.
    image_aspect_ratio_param: str = "aspect_ratio"
    # Selectable output-resolution tiers, keyed by the public ``resolution``
    # value the client sends (``"1.5K"``, ``"2K"``). ``None`` means the model
    # has one resolution and the field is rejected. When set,
    # ``image_default_resolution`` names the tier an omitted field runs at,
    # and that tier's price/size table must equal ``per_image_price_usd`` /
    # ``image_aspect_ratios`` (pinned by a test).
    image_resolutions: Optional[Mapping[str, ImageResolutionTier]] = None
    image_default_resolution: Optional[str] = None
    # USD per image-modality output token, for ``image_output`` models (Gemini
    # "nano banana"). These providers bill image output at a higher rate than
    # text/thinking output: image tokens at this rate, text + thinking tokens at
    # ``output_price_usd``. ``None`` => single-rate billing (all output at
    # ``output_price_usd``). ``google_provider`` folds image+text+thinking into
    # ``completion_tokens`` and breaks out thinking (``reasoning_tokens``), so
    # billing splits reasoning at ``output_price_usd`` and the remainder here.
    image_output_price_usd: Optional[Decimal] = None
    # OpenAI's newest reasoning models (the gpt-5.6 family) apply a default
    # ``reasoning_effort`` that the Chat Completions endpoint rejects when
    # function tools are also present ("Function tools with reasoning_effort are
    # not supported ... use /v1/responses or set reasoning_effort to 'none'").
    # When True and function tools are bound, the gateway routes the request
    # through OpenAI's Responses API instead, which supports reasoning and
    # function tools together (preserving reasoning rather than disabling it).
    # OpenAI provider only; ignored elsewhere.
    responses_api_for_tools: bool = False
    # OpenRouter provider slug to pin the model to (fallbacks off). ``None``
    # routes to the cheapest provider.
    openrouter_provider: Optional[str] = None

    def image_tier(self, resolution: Optional[str]) -> Optional[ImageResolutionTier]:
        """The tier a request runs at, or ``None`` for a single-resolution model.

        An omitted/empty ``resolution`` selects the default tier. Raises
        ``ValueError`` for a value the model does not offer, and for any value
        on a model without tiers — a client that names a resolution expects it
        to bind, and silently ignoring it would bill a different image than the
        one it asked for.
        """
        if resolution is not None and not isinstance(resolution, str):
            raise ValueError("resolution must be a string")
        key = (resolution or "").strip()
        tiers = self.image_resolutions or {}
        if not key:
            if not tiers:
                return None
            assert self.image_default_resolution is not None
            return tiers[self.image_default_resolution]
        if not tiers:
            raise ValueError(
                "This model has a single output resolution; omit `resolution`"
            )
        tier = tiers.get(key)
        if tier is None:
            raise ValueError(
                f"Unsupported resolution {key!r} for this model; "
                f"supported: {', '.join(tiers)}"
            )
        return tier


# Flat USD price per call to the /v1/web_search endpoint.
#
# The gateway runs searches against Exa (see web_search.py), so there is one
# cost to pass through, independent of any model. At our request shape — one
# Exa search plus page text for up to `MAX_NUM_RESULTS` results — Exa charges
# $7/1k requests and $1/1k pages per content type, i.e. ~$0.013 for a 6-result
# search. This rate covers that with a small margin, and is below what three of
# the four native provider searches used to cost (xAI $0.025/unit, Google
# $0.035/request).
#
# The billable unit is "one search that reached Exa": a request that fails
# validation or errors out at Exa returns without a cost block and is not
# settled (see WebSearchOutcome.billable).
WEB_SEARCH_PRICE_USD: Decimal = Decimal("0.015")

# What xAI charges for any slug it retired on 2026-05-15: every such request is
# redirected to a live model and billed at grok-4.3's rate ($1.25 in, $0.20
# cached in, $2.50 out per MTok), whatever name was sent.
_XAI_RETIRED_INPUT_USD: Decimal = Decimal("0.00000125")
_XAI_RETIRED_CACHE_READ_USD: Decimal = Decimal("0.0000002")
_XAI_RETIRED_OUTPUT_USD: Decimal = Decimal("0.0000025")

# xAI doubles all token rates (input, cached input, output) once a request's
# prompt reaches 200k tokens, counting cached tokens toward the threshold
# (docs.x.ai/developers/pricing).
_XAI_LONG_CONTEXT_THRESHOLD: int = 200_000
_XAI_LONG_CONTEXT_MULTIPLIER: Decimal = Decimal("2")

# ByteDance ModelArk image *deployment* endpoints (api_name "ep-…", e.g. Seedance
# 4.5, Seedream 5.0 Lite) return the URL response format and require these extra
# params. The gateway fetches the returned URL and inlines the bytes, so the
# client still receives inline bytes. Shared so the two ep- models stay in sync.
_BYTEDANCE_EP_IMAGE_PARAMS: dict[str, Any] = {
    "sequential_image_generation": "disabled",
    "watermark": False,
    "size": "2K",
    "stream": False,
}

# Seedance 5.0's deployment endpoint rejects ``sequential_image_generation``
# ("not supported by the current model" -> HTTP 400), so it takes the shared
# params minus that field. ``size`` is not here either: it is what the
# resolution tier selects (see ``SEEDANCE_5_0``).
_SEEDANCE_5_IMAGE_PARAMS: dict[str, Any] = {
    "watermark": False,
    "stream": False,
}

# Seedream 5.5's API rejects both ``sequential_image_generation`` and
# ``stream`` ("not currently supported", ModelArk image generation API), so it
# sends neither; ``stream`` defaults to false when omitted. ``size`` comes from
# the resolution tier, as for Seedance 5.0.
_SEEDREAM_5_5_IMAGE_PARAMS: dict[str, Any] = {
    "watermark": False,
}

# 2K-ish explicit dimensions for ModelArk models. The bare ``size: 2K`` config
# remains the auto path, where ModelArk chooses the shape from the prompt or
# reference image.
_BYTEDANCE_2K_ASPECT_SIZES: dict[str, str] = {
    "1:1": "2048x2048",
    "16:9": "2560x1440",
    "9:16": "1440x2560",
    "4:3": "2368x1776",
    "3:4": "1776x2368",
    "3:2": "2496x1664",
    "2:3": "1664x2496",
    "21:9": "3136x1344",
}

# 1.5K-ish explicit dimensions for Seedream 5.0 pro's cheaper tier. ModelArk
# bills that model by output pixel count — one rate at <= 2.61 MP ("1.5K or
# lower"), double above — and accepts any WxH with total pixels in
# [1280x720 = 921,600, 2048x2048x1.1025 = 4,624,220] and ratio in [1/16, 16]
# (docs.byteplus.com/en/docs/ModelArk/1541523). These are the exact-ratio sizes
# nearest ModelArk's own 1.5K mapping (1536x1536, 2048x1152, 1792x1344,
# 1872x1248, 2352x1008 are its documented values), every one under the price
# line. Note Seedream 4.0/4.5/5.0 Lite cannot use this table: their explicit
# sizes have a 2560x1440 floor, so they are flat-priced at the 2K table above.
_BYTEDANCE_1_5K_ASPECT_SIZES: dict[str, str] = {
    "1:1": "1536x1536",
    "16:9": "2048x1152",
    "9:16": "1152x2048",
    "4:3": "1792x1344",
    "3:4": "1344x1792",
    "3:2": "1872x1248",
    "2:3": "1248x1872",
    "21:9": "2352x1008",
}

# gpt-image-2 takes explicit ``WIDTHxHEIGHT`` sizes rather than ratios: it
# accepts any size whose edges are multiples of 16, whose long:short ratio is
# at most 3:1, whose longest edge is <= 3840px, and whose pixel count is
# between 655,360 and 8,294,400. OpenAI's three documented presets
# (1024x1024, 1536x1024, 1024x1536) are kept verbatim; the rest are the
# exact-ratio sizes closest to them in pixel count, so every shape stays
# inside the ~1.0-1.6MP band the flat per-image price is set for (output
# tokens, and so our real cost, scale with pixel count). Omitting the field
# leaves size at OpenAI's ``auto``.
_GPT_IMAGE_ASPECT_SIZES: dict[str, str] = {
    "1:1": "1024x1024",
    "3:2": "1536x1024",
    "2:3": "1024x1536",
    "4:3": "1408x1056",
    "3:4": "1056x1408",
    "5:4": "1280x1024",
    "4:5": "1024x1280",
    "16:9": "1536x864",
    "9:16": "864x1536",
    "21:9": "1792x768",
}

# WaveSpeed's aspect_ratio enum for Qwen Image 3.0 Pro and 3.5 (text-to-image
# and edit share it). WaveSpeed maps ratio + resolution tier to pixels itself, so both
# tiers use the same table and the values pass through unchanged.
_WAVESPEED_QWEN_IMAGE_ASPECT_RATIOS: dict[str, str] = {
    ratio: ratio
    for ratio in (
        "1:1",
        "1:2",
        "2:1",
        "1:3",
        "3:1",
        "2:3",
        "3:2",
        "3:4",
        "4:3",
        "4:5",
        "5:4",
        "9:16",
        "16:9",
        "9:21",
        "21:9",
    )
}
# MiniMax H3 Image on WaveSpeed (text-to-image and edit) takes the same
# fifteen ratios, passed through unchanged.
_WAVESPEED_MINIMAX_H3_ASPECT_RATIOS = _WAVESPEED_QWEN_IMAGE_ASPECT_RATIOS

# Muse Image 2 on WaveSpeed (text-to-image and edit) takes eleven ratios,
# passed through unchanged; WaveSpeed maps ratio + resolution to pixels.
_WAVESPEED_MUSE_IMAGE_2_ASPECT_RATIOS: dict[str, str] = {
    ratio: ratio
    for ratio in (
        "1:1",
        "3:2",
        "2:3",
        "4:3",
        "3:4",
        "16:9",
        "9:16",
        "21:9",
        "9:21",
        "4:1",
        "1:4",
    )
}

# WaveSpeed's Krea 3 takes explicit ``width*height`` sizes (multiples of 16)
# and bills by them: $0.03 per started megapixel (1,048,576 px) of output, and
# the same again for each reference image. Every size in a table stays at or
# under its tier's billed area — 1 MP for 1K, 4 MP for 2K — so the flat tier
# price is never below what WaveSpeed charges. The ratio set is Krea's own.
_WAVESPEED_KREA_1K_SIZES: dict[str, str] = {
    "1:1": "1024*1024",
    "4:3": "1152*864",
    "3:4": "864*1152",
    "3:2": "1248*832",
    "2:3": "832*1248",
    "16:9": "1360*768",
    "9:16": "768*1360",
    "5:4": "1136*912",
    "4:5": "912*1136",
    "21:9": "1536*656",
}
_WAVESPEED_KREA_2K_SIZES: dict[str, str] = {
    "1:1": "2048*2048",
    "4:3": "2304*1728",
    "3:4": "1728*2304",
    "3:2": "2496*1664",
    "2:3": "1664*2496",
    "16:9": "2720*1536",
    "9:16": "1536*2720",
    "5:4": "2272*1824",
    "4:5": "1824*2272",
    "21:9": "3072*1312",
}

_GEMINI_IMAGE_ASPECT_RATIOS: dict[str, str] = {
    ratio: ratio
    for ratio in (
        "1:1",
        "1:4",
        "1:8",
        "2:3",
        "3:2",
        "3:4",
        "4:1",
        "4:3",
        "4:5",
        "5:4",
        "8:1",
        "9:16",
        "16:9",
        "21:9",
    )
}

_GROK_IMAGE_ASPECT_RATIOS: dict[str, str] = {
    ratio: ratio
    for ratio in (
        "1:1",
        "16:9",
        "9:16",
        "4:3",
        "3:4",
        "3:2",
        "2:3",
        "2:1",
        "1:2",
        "19.5:9",
        "9:19.5",
        "20:9",
        "9:20",
        "21:9",
        "5:2",
    )
}


@unique
class SupportedModel(Enum):
    # ── OpenAI ──────────────────────────────────────────────────────────
    # OpenAI caches prompt prefixes automatically (no request flag). Cache
    # prices are the "Cached input" and "Short context 30m write" columns of
    # the Standard tier (developers.openai.com/api/docs/pricing, 2026-12-11).
    # Reads are 0.1x input (0.05x on GPT-6.2). From GPT-5.6 on, a write is
    # billed at 1.25x input for the default 30-minute lifetime (the gateway
    # never asks for the 12h one); earlier models charge no write premium, so
    # they set no cache_write_price_usd. gpt-5, gpt-5-mini, gpt-4.1-nano, o3
    # and o4-mini have no published row any more and keep billing hits at
    # the input rate.
    GPT_4_1 = ModelConfig(
        provider="openai",
        api_name="gpt-4.1-2025-04-14",
        input_price_usd=Decimal("0.000002"),
        output_price_usd=Decimal("0.000008"),
        cache_read_price_usd=Decimal("0.0000005"),
    )
    GPT_4_1_MINI = ModelConfig(
        provider="openai",
        api_name="gpt-4.1-mini",
        input_price_usd=Decimal("0.0000004"),
        output_price_usd=Decimal("0.0000016"),
        cache_read_price_usd=Decimal("0.0000001"),
    )
    # Shuts down 2026-10-23 (OpenAI names this exact slug, not a dated
    # snapshot, so it stops resolving that day). Replacement: gpt-5.6-luna.
    # Dropped from the SDK already; kept here for older SDK versions until the
    # date. Same for o4-mini below (replacement: gpt-5.6-terra).
    GPT_4_1_NANO = ModelConfig(
        provider="openai",
        api_name="gpt-4.1-nano",
        input_price_usd=Decimal("0.0000001"),
        output_price_usd=Decimal("0.0000004"),
    )
    # o3, gpt-5 and gpt-5-mini are undated aliases of snapshots that shut down
    # on 2026-12-11 (o3-2025-04-16, gpt-5-2025-08-07, gpt-5-mini-2025-08-07).
    # OpenAI does not document whether such an alias is repointed to a
    # successor or retired with its snapshot. If it is repointed, these become
    # mispriced the way the retired xAI slugs were, so revisit before then.
    O3 = ModelConfig(
        provider="openai",
        api_name="o3",
        input_price_usd=Decimal("0.00001"),
        output_price_usd=Decimal("0.00004"),
        force_temperature=1.0,
    )
    O4_MINI = ModelConfig(
        provider="openai",
        api_name="o4-mini",
        input_price_usd=Decimal("0.0000011"),
        output_price_usd=Decimal("0.0000044"),
        force_temperature=1.0,
    )
    GPT_5 = ModelConfig(
        provider="openai",
        api_name="gpt-5",
        input_price_usd=Decimal("0.00000125"),
        output_price_usd=Decimal("0.00001"),
    )
    GPT_5_MINI = ModelConfig(
        provider="openai",
        api_name="gpt-5-mini",
        input_price_usd=Decimal("0.00000025"),
        output_price_usd=Decimal("0.000002"),
    )
    GPT_5_2 = ModelConfig(
        provider="openai",
        api_name="gpt-5.2",
        input_price_usd=Decimal("0.00000175"),
        output_price_usd=Decimal("0.000014"),
        cache_read_price_usd=Decimal("0.000000175"),
    )
    GPT_5_4 = ModelConfig(
        provider="openai",
        api_name="gpt-5.4",
        input_price_usd=Decimal("0.0000025"),
        output_price_usd=Decimal("0.000015"),
        cache_read_price_usd=Decimal("0.00000025"),
    )
    GPT_5_4_MINI = ModelConfig(
        provider="openai",
        api_name="gpt-5.4-mini",
        input_price_usd=Decimal("0.00000075"),
        output_price_usd=Decimal("0.0000045"),
        cache_read_price_usd=Decimal("0.000000075"),
    )
    GPT_5_4_NANO = ModelConfig(
        provider="openai",
        api_name="gpt-5.4-nano",
        input_price_usd=Decimal("0.0000002"),
        output_price_usd=Decimal("0.00000125"),
        cache_read_price_usd=Decimal("0.00000002"),
    )
    GPT_5_5 = ModelConfig(
        provider="openai",
        api_name="gpt-5.5",
        input_price_usd=Decimal("0.000005"),
        output_price_usd=Decimal("0.00003"),
        cache_read_price_usd=Decimal("0.0000005"),
    )
    GPT_5_6_SOL = ModelConfig(
        provider="openai",
        api_name="gpt-5.6-sol",
        input_price_usd=Decimal("0.000005"),
        output_price_usd=Decimal("0.00003"),
        cache_read_price_usd=Decimal("0.0000005"),
        cache_write_price_usd=Decimal("0.00000625"),
        responses_api_for_tools=True,
    )
    GPT_5_6_TERRA = ModelConfig(
        provider="openai",
        api_name="gpt-5.6-terra",
        input_price_usd=Decimal("0.0000025"),
        output_price_usd=Decimal("0.000015"),
        cache_read_price_usd=Decimal("0.0000002"),
        cache_write_price_usd=Decimal("0.0000025"),
        responses_api_for_tools=True,
    )
    GPT_5_6_LUNA = ModelConfig(
        provider="openai",
        api_name="gpt-5.6-luna",
        input_price_usd=Decimal("0.000001"),
        output_price_usd=Decimal("0.000006"),
        cache_read_price_usd=Decimal("0.00000002"),
        cache_write_price_usd=Decimal("0.00000025"),
        responses_api_for_tools=True,
    )
    # GPT-6.3 Astra (released 2026-12-11) — point release of GPT-6.2 Astra at
    # the same price: $8/$40 per MTok, cached input $0.40 (0.05x), 30-minute
    # cache write $10 (1.25x) (OpenAI model page, standard tier, <=272K input).
    # 1.05M context window. Same reasoning_effort/function-tools conflict on
    # Chat Completions as the rest of the GPT-6 family, so tools go through the
    # Responses API. OpenAI's model page does not say whether `temperature` is
    # accepted; every earlier GPT-6 model rejects it, so supports_temperature=False.
    GPT_6_3_ASTRA = ModelConfig(
        provider="openai",
        api_name="gpt-6.3-astra",
        input_price_usd=Decimal("0.000008"),
        output_price_usd=Decimal("0.00004"),
        cache_read_price_usd=Decimal("0.0000004"),
        cache_write_price_usd=Decimal("0.00001"),
        responses_api_for_tools=True,
        supports_temperature=False,
    )
    # GPT-6.2 Astra and GPT-6.2 Sol (released 2026-11-17) — point releases of
    # GPT-6 Astra and GPT-6 Sol that finish tasks in fewer output tokens.
    # Astra is $8/$40 per MTok (20% under GPT-6 Astra's $10/$50); Sol keeps
    # $2/$10 (OpenAI pricing page, standard tier, <=272K input). Both have a
    # 1.05M context window. Same reasoning_effort/function-tools conflict on
    # Chat Completions as the GPT-6 and gpt-5.6 families, so tools go through
    # the Responses API. OpenAI's model pages do not say whether `temperature`
    # is accepted; every earlier GPT-6 model rejects it, so supports_temperature=False.
    GPT_6_2_ASTRA = ModelConfig(
        provider="openai",
        api_name="gpt-6.2-astra",
        input_price_usd=Decimal("0.000008"),
        output_price_usd=Decimal("0.00004"),
        cache_read_price_usd=Decimal("0.0000004"),
        cache_write_price_usd=Decimal("0.00001"),
        responses_api_for_tools=True,
        supports_temperature=False,
    )
    GPT_6_2_SOL = ModelConfig(
        provider="openai",
        api_name="gpt-6.2-sol",
        input_price_usd=Decimal("0.000002"),
        output_price_usd=Decimal("0.00001"),
        cache_read_price_usd=Decimal("0.0000001"),
        cache_write_price_usd=Decimal("0.0000025"),
        responses_api_for_tools=True,
        supports_temperature=False,
    )
    # GPT-6 Astra — OpenAI's flagship successor to the gpt-5.6 family (GA
    # 2026-09-03). Ships with native web search, code interpreter, hosted
    # shell, apply-patch, computer use and MCP. Priced at $10/$50 per MTok.
    # Same reasoning_effort/function-tools conflict on Chat Completions as the
    # gpt-5.6 family, so it also routes through the Responses API for tools.
    # Reasoning-only sampling: the API rejects `temperature` with HTTP 400
    # ("Unsupported parameter"), so supports_temperature=False.
    GPT_6_ASTRA = ModelConfig(
        provider="openai",
        api_name="gpt-6-astra",
        input_price_usd=Decimal("0.00001"),
        output_price_usd=Decimal("0.00005"),
        cache_read_price_usd=Decimal("0.000001"),
        cache_write_price_usd=Decimal("0.0000125"),
        responses_api_for_tools=True,
        supports_temperature=False,
    )
    # GPT-6 Sol and GPT-6 Luna — cheaper GPT-6-family siblings of Astra
    # (released 2026-09-22), not a continuation of gpt-5.6-sol/terra/luna
    # (those stay registered as-is). Sol targets coding/complex-reasoning
    # workloads at $2/$10 per MTok; Luna targets high-volume/latency-sensitive
    # work (chat, classification, light agentic tasks) at $0.10/$0.50 per
    # MTok. Same reasoning_effort/function-tools conflict on Chat Completions
    # as Astra and the gpt-5.6 family, so both route through the Responses API
    # for tools. Both reject `temperature` values other than the default (1)
    # ("Unsupported value: 'temperature' does not support 0 with this model.
    # Only the default (1) value is supported"), so supports_temperature=False
    # — same reasoning-only sampling restriction as Astra.
    GPT_6_SOL = ModelConfig(
        provider="openai",
        api_name="gpt-6-sol",
        input_price_usd=Decimal("0.000002"),
        output_price_usd=Decimal("0.00001"),
        cache_read_price_usd=Decimal("0.0000002"),
        cache_write_price_usd=Decimal("0.0000025"),
        responses_api_for_tools=True,
        supports_temperature=False,
    )
    GPT_6_LUNA = ModelConfig(
        provider="openai",
        api_name="gpt-6-luna",
        input_price_usd=Decimal("0.0000001"),
        output_price_usd=Decimal("0.0000005"),
        cache_read_price_usd=Decimal("0.00000001"),
        cache_write_price_usd=Decimal("0.000000125"),
        responses_api_for_tools=True,
        supports_temperature=False,
    )
    # Image generation via OpenAI's /images/generations endpoint (gpt-image).
    # Unlike DALL·E, gpt-image models always return base64 (``b64_json``) and
    # reject the ``response_format`` field, so it's omitted. Image-to-image
    # editing and multi-image compositing (e.g. "add this logo to this photo")
    # live on OpenAI's separate ``/images/edits`` endpoint, which takes the
    # reference images as multipart file uploads rather than a JSON ``image``
    # field — so reference turns are routed there via ``image_edit_endpoint``
    # (up to 10 references per request). Quality remains pinned to medium while
    # size defaults to auto unless the caller selects a shape.
    # Billed at a flat $0.05 per generated image; token prices unused.
    GPT_IMAGE_2 = ModelConfig(
        provider="openai",
        api_name="gpt-image-2",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.05"),
        image_response_format=None,
        image_supports_reference=True,
        image_edit_endpoint="/images/edits",
        image_extra_params={"quality": "medium"},
        image_aspect_ratios=_GPT_IMAGE_ASPECT_SIZES,
        image_aspect_ratio_param="size",
    )
    # GPT-Image-2.6 Sunburst — successor to 2.5 Sunburst (OpenAI model page: text $5/$1.25 cached,
    # image in $8/$2 cached, image out $30 per MTok — same as 2.5, so same flat per-image
    # approximation). Only /images/generations + /images/edits.
    GPT_IMAGE_2_6_SUNBURST = ModelConfig(
        provider="openai",
        api_name="gpt-image-2.6-sunburst",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.05"),
        image_response_format=None,
        image_supports_reference=True,
        image_edit_endpoint="/images/edits",
        image_extra_params={"quality": "medium"},
        image_aspect_ratios=_GPT_IMAGE_ASPECT_SIZES,
        image_aspect_ratio_param="size",
    )
    # GPT-Image-2.6 Flare — successor to 2.5 Flare; same endpoints, token rates and request shaping.
    GPT_IMAGE_2_6_FLARE = ModelConfig(
        provider="openai",
        api_name="gpt-image-2.6-flare",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.05"),
        image_response_format=None,
        image_supports_reference=True,
        image_edit_endpoint="/images/edits",
        image_extra_params={"quality": "medium"},
        image_aspect_ratios=_GPT_IMAGE_ASPECT_SIZES,
        image_aspect_ratio_param="size",
    )
    # GPT-Image-2.5 Flare — OpenAI's fastest model for high-quality, everyday
    # image generation (GA 2026-09-08), positioned as the general-purpose
    # successor to gpt-image-2 (50% lower latency, better reference-photo
    # fidelity). Same /images/generations + /images/edits endpoints,
    # b64-only output (response_format omitted, as with gpt-image-2), and
    # per OpenAI's model page "token rates align with GPT Image 2" — text
    # $5/$1.25(cached) per MTok, image input $8/$2(cached) per MTok, image
    # output $30 per MTok — so the same flat per-image approximation as
    # gpt-image-2 applies.
    GPT_IMAGE_2_5_FLARE = ModelConfig(
        provider="openai",
        api_name="gpt-image-2.5-flare",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.05"),
        image_response_format=None,
        image_supports_reference=True,
        image_edit_endpoint="/images/edits",
        image_extra_params={"quality": "medium"},
        image_aspect_ratios=_GPT_IMAGE_ASPECT_SIZES,
        image_aspect_ratio_param="size",
    )
    # GPT-Image-2.5 Sunburst — OpenAI's most capable image model, favoring
    # editing precision over latency for premium/production workflows (GA
    # 2026-09-08, same day as Flare). Only reachable via /images/generations
    # and /images/edits (not chat/Responses/Batch), same request shaping and
    # token rates as Flare/gpt-image-2.
    GPT_IMAGE_2_5_SUNBURST = ModelConfig(
        provider="openai",
        api_name="gpt-image-2.5-sunburst",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.05"),
        image_response_format=None,
        image_supports_reference=True,
        image_edit_endpoint="/images/edits",
        image_extra_params={"quality": "medium"},
        image_aspect_ratios=_GPT_IMAGE_ASPECT_SIZES,
        image_aspect_ratio_param="size",
    )

    # ── Anthropic ───────────────────────────────────────────────────────
    # Cache prices are the "Cache hits and refreshes" and "5m cache writes"
    # columns of platform.claude.com/docs/en/about-claude/pricing (0.1x input
    # on most models, 0.05x on Opus/Sonnet 5.5 and 5.6, 0.025x on Fable 5.1/5.2;
    # writes 1.25x). The backend asks for the default 5-minute cache, so the
    # 1-hour write rate (2x) is never incurred.
    CLAUDE_SONNET_4_5 = ModelConfig(
        provider="anthropic",
        api_name="claude-sonnet-4-5",
        input_price_usd=Decimal("0.000003"),
        output_price_usd=Decimal("0.000015"),
        cache_read_price_usd=Decimal("0.0000003"),
        cache_write_price_usd=Decimal("0.00000375"),
    )
    CLAUDE_SONNET_4_6 = ModelConfig(
        provider="anthropic",
        api_name="claude-sonnet-4-6",
        input_price_usd=Decimal("0.000003"),
        output_price_usd=Decimal("0.000015"),
        cache_read_price_usd=Decimal("0.0000003"),
        cache_write_price_usd=Decimal("0.00000375"),
    )
    # Claude Sonnet 5.6 — successor to Sonnet 5.5, released 2026-12-21 at the
    # same $2/$10 per MTok. Thinking is always on, at `medium` effort by
    # default (5.5 defaulted to `high`); sending temperature, top_p or top_k
    # returns HTTP 400, so supports_temperature=False.
    CLAUDE_SONNET_5_6 = ModelConfig(
        provider="anthropic",
        api_name="claude-sonnet-5-6",
        input_price_usd=Decimal("0.000002"),
        output_price_usd=Decimal("0.00001"),
        cache_read_price_usd=Decimal("0.0000001"),
        cache_write_price_usd=Decimal("0.0000025"),
        supports_temperature=False,
    )
    # Claude Sonnet 5.5 — released 2026-09-28 at $2/$10 per
    # MTok (below Sonnet 5's $3/$15). Adaptive thinking; setting temperature,
    # top_p or top_k to a non-default value returns HTTP 400, so
    # supports_temperature=False.
    CLAUDE_SONNET_5_5 = ModelConfig(
        provider="anthropic",
        api_name="claude-sonnet-5-5",
        input_price_usd=Decimal("0.000002"),
        output_price_usd=Decimal("0.00001"),
        cache_read_price_usd=Decimal("0.0000001"),
        cache_write_price_usd=Decimal("0.0000025"),
        supports_temperature=False,
    )
    # Claude Sonnet 5 — near-Opus quality on coding/agentic work at Sonnet cost.
    # Adaptive-thinking-only; like Opus 4.7+ it rejects the `temperature` field
    # (HTTP 400), so supports_temperature=False. $2/$10 per MTok: announced as
    # an introductory rate through 2026-08-31, it is now the standard price,
    # and the scheduled rise to $3/$15 will not occur
    # (platform.claude.com/docs/en/about-claude/pricing, footnote 3).
    CLAUDE_SONNET_5 = ModelConfig(
        provider="anthropic",
        api_name="claude-sonnet-5",
        input_price_usd=Decimal("0.000002"),
        output_price_usd=Decimal("0.00001"),
        cache_read_price_usd=Decimal("0.0000002"),
        cache_write_price_usd=Decimal("0.0000025"),
        supports_temperature=False,
    )
    # Claude Haiku 5.5 — successor to Haiku 4.5, released 2026-10-07. Priced by
    # prompt length: $0.10/$0.50 per MTok ($0.01 cache read, $0.125 5m write)
    # for prompts up to 100k tokens, and 5x all rates above 100k tokens
    # (platform.claude.com/docs/en/about-claude/pricing). Adaptive thinking;
    # a non-default temperature/top_p/top_k returns HTTP 400, so
    # supports_temperature=False.
    CLAUDE_HAIKU_5_5 = ModelConfig(
        provider="anthropic",
        api_name="claude-haiku-5-5",
        input_price_usd=Decimal("0.0000001"),
        output_price_usd=Decimal("0.0000005"),
        cache_read_price_usd=Decimal("0.00000001"),
        cache_write_price_usd=Decimal("0.000000125"),
        long_context_threshold=100_001,
        long_context_multiplier=Decimal("5"),
        supports_temperature=False,
    )
    CLAUDE_HAIKU_4_5 = ModelConfig(
        provider="anthropic",
        api_name="claude-haiku-4-5-20251001",
        input_price_usd=Decimal("0.000001"),
        output_price_usd=Decimal("0.000005"),
        cache_read_price_usd=Decimal("0.0000001"),
        cache_write_price_usd=Decimal("0.00000125"),
    )
    CLAUDE_OPUS_4_5 = ModelConfig(
        provider="anthropic",
        api_name="claude-opus-4-5-20251101",
        input_price_usd=Decimal("0.000005"),
        output_price_usd=Decimal("0.000025"),
        cache_read_price_usd=Decimal("0.0000005"),
        cache_write_price_usd=Decimal("0.00000625"),
    )
    CLAUDE_OPUS_4_6 = ModelConfig(
        provider="anthropic",
        api_name="claude-opus-4-6",
        input_price_usd=Decimal("0.000005"),
        output_price_usd=Decimal("0.000025"),
        cache_read_price_usd=Decimal("0.0000005"),
        cache_write_price_usd=Decimal("0.00000625"),
    )
    CLAUDE_OPUS_4_7 = ModelConfig(
        provider="anthropic",
        api_name="claude-opus-4-7",
        input_price_usd=Decimal("0.000005"),
        output_price_usd=Decimal("0.000025"),
        cache_read_price_usd=Decimal("0.0000005"),
        cache_write_price_usd=Decimal("0.00000625"),
        supports_temperature=False,
    )
    CLAUDE_OPUS_4_8 = ModelConfig(
        provider="anthropic",
        api_name="claude-opus-4-8",
        input_price_usd=Decimal("0.000005"),
        output_price_usd=Decimal("0.000025"),
        cache_read_price_usd=Decimal("0.0000005"),
        cache_write_price_usd=Decimal("0.00000625"),
        supports_temperature=False,
    )
    # Claude Opus 5.6 — successor to Opus 5.5, released 2026-12-21 at the same
    # $4/$20 per MTok. Thinking is always on; sending temperature, top_p or
    # top_k returns HTTP 400, so supports_temperature=False. Unlike Opus 5.5 it
    # is a "Covered Model", like the Fable models: Anthropic retains data for
    # 30 days unless the organization is approved for zero retention, and
    # answers 400 when retention is off.
    CLAUDE_OPUS_5_6 = ModelConfig(
        provider="anthropic",
        api_name="claude-opus-5-6",
        input_price_usd=Decimal("0.000004"),
        output_price_usd=Decimal("0.00002"),
        cache_read_price_usd=Decimal("0.0000002"),
        cache_write_price_usd=Decimal("0.000005"),
        supports_temperature=False,
    )
    # Claude Opus 5.5 — successor to Opus 5, GA 2026-09-22. Leads on agentic
    # coding/knowledge-work benchmarks while costing 20% less than Opus 5
    # ($4/$20 vs $5/$25 per MTok). Adaptive-thinking-only (always on, can't be
    # disabled); like Opus 4.7+ it rejects the `temperature` field (HTTP 400),
    # so supports_temperature=False.
    CLAUDE_OPUS_5_5 = ModelConfig(
        provider="anthropic",
        api_name="claude-opus-5-5",
        input_price_usd=Decimal("0.000004"),
        output_price_usd=Decimal("0.00002"),
        cache_read_price_usd=Decimal("0.0000002"),
        cache_write_price_usd=Decimal("0.000005"),
        supports_temperature=False,
    )
    # Claude Opus 5 — the current Opus, a drop-in upgrade at Opus 4.8's pricing
    # ($5/$25 per MTok). Adaptive-thinking-only; like Opus 4.7+ it rejects the
    # `temperature` field (HTTP 400), so supports_temperature=False.
    CLAUDE_OPUS_5 = ModelConfig(
        provider="anthropic",
        api_name="claude-opus-5",
        input_price_usd=Decimal("0.000005"),
        output_price_usd=Decimal("0.000025"),
        cache_read_price_usd=Decimal("0.0000005"),
        cache_write_price_usd=Decimal("0.00000625"),
        supports_temperature=False,
    )
    # Claude Fable 5 — Anthropic's most capable widely released model (GA on the
    # first-party API from 2026-06-09). Adaptive-thinking-only; like Opus 4.7+ it
    # rejects `temperature` (HTTP 400), so supports_temperature=False.
    CLAUDE_FABLE_5 = ModelConfig(
        provider="anthropic",
        api_name="claude-fable-5",
        input_price_usd=Decimal("0.00001"),
        output_price_usd=Decimal("0.00005"),
        cache_read_price_usd=Decimal("0.000001"),
        cache_write_price_usd=Decimal("0.0000125"),
        supports_temperature=False,
    )
    # Claude Fable 5.2 — successor to Fable 5.1, released 2026-11-09 at $8/$40
    # per MTok (platform.claude.com/docs/en/about-claude/pricing). Adaptive-
    # thinking-only; the docs say to omit `temperature`, `top_p` and `top_k`,
    # so supports_temperature=False.
    CLAUDE_FABLE_5_2 = ModelConfig(
        provider="anthropic",
        api_name="claude-fable-5-2",
        input_price_usd=Decimal("0.000008"),
        output_price_usd=Decimal("0.00004"),
        cache_read_price_usd=Decimal("0.0000002"),
        cache_write_price_usd=Decimal("0.00001"),
        supports_temperature=False,
    )
    # Claude Fable 5.1 — successor to Fable 5, GA on the first-party API from
    # 2026-09-01. Same $10/$50 per MTok sticker as Fable 5. Adaptive-
    # thinking-only; like Fable 5 and Opus 4.7+ it rejects the `temperature`
    # field (HTTP 400), so supports_temperature=False.
    CLAUDE_FABLE_5_1 = ModelConfig(
        provider="anthropic",
        api_name="claude-fable-5-1",
        input_price_usd=Decimal("0.00001"),
        output_price_usd=Decimal("0.00005"),
        cache_read_price_usd=Decimal("0.00000025"),
        cache_write_price_usd=Decimal("0.0000125"),
        supports_temperature=False,
    )

    # ── Google Gemini ───────────────────────────────────────────────────
    # Note: gemini-2.5-flash, gemini-2.5-pro and gemini-2.5-flash-lite are
    # still served. A previous note here said they were "scheduled for
    # deprecation on June 17, 2026 (flash-lite: July 22, 2026)"; those dates
    # passed and Google's deprecation list does not carry them, so the note was
    # wrong. The Gemini 3 models below are still the better default for new
    # integrations. (Google did retire gemini-3.1-flash-image-preview on
    # 2026-06-25 — the registry calls the GA gemini-3.1-flash-image, not that
    # preview.)
    GEMINI_2_5_FLASH = ModelConfig(
        provider="google",
        api_name="gemini-2.5-flash",
        input_price_usd=Decimal("0.0000003"),
        output_price_usd=Decimal("0.0000025"),
        thinking_budget=0,
    )
    GEMINI_2_5_PRO = ModelConfig(
        provider="google",
        api_name="gemini-2.5-pro",
        input_price_usd=Decimal("0.00000125"),
        output_price_usd=Decimal("0.00001"),
        thinking_budget=128,
    )
    GEMINI_2_5_FLASH_LITE = ModelConfig(
        provider="google",
        api_name="gemini-2.5-flash-lite",
        input_price_usd=Decimal("0.0000001"),
        output_price_usd=Decimal("0.0000004"),
        thinking_budget=0,
    )
    GEMINI_3_FLASH_PREVIEW = ModelConfig(
        provider="google",
        api_name="gemini-3-flash-preview",
        input_price_usd=Decimal("0.0000005"),
        output_price_usd=Decimal("0.000003"),
    )
    GEMINI_3_1_PRO_PREVIEW = ModelConfig(
        provider="google",
        api_name="gemini-3.1-pro-preview",
        input_price_usd=Decimal("0.000002"),
        output_price_usd=Decimal("0.000012"),
        thinking_budget=128,
    )
    # Native image generation ("nano banana"). Google bills output at two rates:
    # text/thinking at $1.50/MTok and images at $30/MTok (~1290 tokens per
    # 1024x1024 image ≈ $0.039/image); input (text/image) is $0.30/MTok.
    GEMINI_2_5_FLASH_IMAGE = ModelConfig(
        provider="google",
        api_name="gemini-2.5-flash-image",
        input_price_usd=Decimal("0.0000003"),
        output_price_usd=Decimal("0.0000015"),
        image_output=True,
        image_output_price_usd=Decimal("0.00003"),
        image_aspect_ratios={
            ratio: ratio
            for ratio in (
                "1:1",
                "2:3",
                "3:2",
                "3:4",
                "4:3",
                "4:5",
                "5:4",
                "9:16",
                "16:9",
                "21:9",
            )
        },
    )
    # Native image generation ("nano banana 2"), the latest Gemini image model.
    # Google bills output at two rates: text/thinking at $3/MTok and images at
    # $60/MTok (~1120 tokens per 1K image ≈ $0.067/image; $0.045/0.101/0.151 at
    # 0.5K/2K/4K); input (text/image) is $0.50/MTok.
    GEMINI_3_1_FLASH_IMAGE = ModelConfig(
        provider="google",
        api_name="gemini-3.1-flash-image",
        input_price_usd=Decimal("0.0000005"),
        output_price_usd=Decimal("0.000003"),
        image_output=True,
        image_output_price_usd=Decimal("0.00006"),
        image_aspect_ratios=_GEMINI_IMAGE_ASPECT_RATIOS,
    )
    # Native image generation ("nano banana 2.1"), successor to Nano Banana 2,
    # released 2026-10-06. Google bills output at two rates: text/thinking at
    # $7.50/MTok and images at $30/MTok ($0.0336/0.0504/0.113 per 1K/2K/4K
    # image); input (text/image) is $1.50/MTok
    # (ai.google.dev/gemini-api/docs/pricing). The API id has no `-image` suffix.
    GEMINI_NANO_BANANA_2_1 = ModelConfig(
        provider="google",
        api_name="gemini-nano-banana-2.1",
        input_price_usd=Decimal("0.0000015"),
        output_price_usd=Decimal("0.0000075"),
        image_output=True,
        image_output_price_usd=Decimal("0.00003"),
        image_aspect_ratios=_GEMINI_IMAGE_ASPECT_RATIOS,
    )
    # Native image generation ("nano banana 3"), successor to Nano Banana 2.1
    # (stable, December 2026): adds 8K output, alpha transparency and layer
    # decomposition. Priced exactly as 2.1: input (text/image/video) $1.50/MTok,
    # text/thinking output $7.50/MTok, image output $30/MTok ($0.0336/0.0504/
    # 0.113/0.3402 per 1K/2K/4K/8K image) (aistudio.google.com/docs/pricing).
    # Its model page lists no sampling parameters at all, so temperature is
    # omitted rather than risked: a rejected field would fail every request.
    GEMINI_NANO_BANANA_3 = ModelConfig(
        provider="google",
        api_name="gemini-nano-banana-3",
        input_price_usd=Decimal("0.0000015"),
        output_price_usd=Decimal("0.0000075"),
        supports_temperature=False,
        # Rejects max_output_tokens with 400 INVALID_ARGUMENT, so it is omitted.
        supports_max_tokens=False,
        image_output=True,
        image_output_price_usd=Decimal("0.00003"),
        image_aspect_ratios=_GEMINI_IMAGE_ASPECT_RATIOS,
    )
    GEMINI_3_5_FLASH = ModelConfig(
        provider="google",
        api_name="gemini-3.5-flash",
        input_price_usd=Decimal("0.0000015"),
        output_price_usd=Decimal("0.000009"),
    )
    GEMINI_3_5_FLASH_LITE = ModelConfig(
        provider="google",
        api_name="gemini-3.5-flash-lite",
        input_price_usd=Decimal("0.0000003"),
        output_price_usd=Decimal("0.0000025"),
    )
    GEMINI_3_6_FLASH = ModelConfig(
        provider="google",
        api_name="gemini-3.6-flash",
        input_price_usd=Decimal("0.0000015"),
        output_price_usd=Decimal("0.0000075"),
    )
    # Promotional standard pricing through December 31, 2026.
    GEMINI_3_7_FLASH = ModelConfig(
        provider="google",
        api_name="gemini-3.7-flash",
        input_price_usd=Decimal("0.00000075"),
        output_price_usd=Decimal("0.00000375"),
    )
    GEMINI_3_8_FLASH = ModelConfig(
        provider="google",
        api_name="gemini-3.8-flash",
        input_price_usd=Decimal("0.00000075"),
        output_price_usd=Decimal("0.00000375"),
    )
    # Gemini 4 Argon — Google's flagship (generally available on the paid
    # Gemini API 2026-10-13; text/image/video/audio/PDF in, text out, 1M
    # context). Priced at Google's standard $4/$20 per MTok, NOT the
    # introductory $2/$10 that runs to 2026-11-30 (never price at promotional
    # rates; ai.google.dev/gemini-api/docs/pricing). Google's
    # model page lists no sampling-parameter support, so per the add-gateway-model
    # rule for undocumented new models it is registered with
    # supports_temperature=False rather than risk a 400 on every request.
    GEMINI_4_ARGON = ModelConfig(
        provider="google",
        api_name="gemini-4-argon",
        input_price_usd=Decimal("0.000004"),
        output_price_usd=Decimal("0.00002"),
        supports_temperature=False,
    )
    # Gemini 4 Carbon — Google's strongest model, built on Argon for the
    # hardest long-horizon/multi-step reasoning (paid Gemini API, 2026-11-10;
    # text/image/video/audio/PDF in, text out, 1M context). Same sticker as
    # Argon: priced at the standard $4/$20 per MTok, NOT the introductory
    # $2/$10 that runs to 2026-11-30 (aistudio.google.com/docs/pricing).
    # Google's "What's new in Gemini 4 Carbon" page says to remove
    # `temperature`, `top_p` and `top_k` from requests, so the field is omitted.
    GEMINI_4_CARBON = ModelConfig(
        provider="google",
        api_name="gemini-4-carbon",
        input_price_usd=Decimal("0.000004"),
        output_price_usd=Decimal("0.00002"),
        supports_temperature=False,
    )
    # Gemini 4 Neon — sits between Carbon and Hydrogen (paid Gemini API, GA
    # 2026-11-18; 1M context, thinking levels low/medium/high/xhigh, default
    # high). Google names it the replacement for Argon in the Gemini app.
    # Standard $3/$15 per MTok with no introductory rate
    # (aistudio.google.com/docs/pricing; same figures in Google's launch post).
    # Gemini 4 models no longer honour `temperature`/`top_p`/`top_k` (Gemini
    # API docs: deprecation warning now, 400 in a future release), and Neon
    # has no developer guide saying otherwise yet, so the field is omitted
    # like the rest of the family.
    GEMINI_4_NEON = ModelConfig(
        provider="google",
        api_name="gemini-4-neon",
        input_price_usd=Decimal("0.000003"),
        output_price_usd=Decimal("0.000015"),
        supports_temperature=False,
    )
    # Gemini 4 Hydrogen — Google's named replacement for Gemini 3.8 Flash
    # (paid Gemini API, 2026-11-13; text/image/video/audio/PDF in, text out,
    # 1M context). Standard $1.50/$7.50 per MTok with no introductory rate
    # (aistudio.google.com/docs/pricing) — the same rate 3.8 Flash moves to on
    # 2027-01-01. Google's migration notes say `temperature`, `top_p` and
    # `top_k` are no longer honoured on Gemini 4 models, so the field is
    # omitted like Argon and Carbon.
    GEMINI_4_HYDROGEN = ModelConfig(
        provider="google",
        api_name="gemini-4-hydrogen",
        input_price_usd=Decimal("0.0000015"),
        output_price_usd=Decimal("0.0000075"),
        supports_temperature=False,
    )
    # Gemini Helium — Google's replacement for Gemini 4 Hydrogen (paid Gemini
    # API, stable 2026-12-18; text/image/video/audio/PDF in, text out, 1M
    # context, thinking levels minimal..xhigh). Standard $1.50/$7.50 per MTok,
    # the same as Hydrogen (aistudio.google.com/docs/pricing; OpenRouter's
    # google/gemini-helium lists the same). The model page says nothing about
    # temperature/top_p/top_k, and Gemini 4 models no longer honour them, so
    # per the add-gateway-model rule for undocumented new models the field is
    # omitted. Google's implicit-cache read rate ($0.075) is not registered,
    # like the rest of the Gemini family: hits bill at the input rate.
    GEMINI_HELIUM = ModelConfig(
        provider="google",
        api_name="gemini-helium",
        input_price_usd=Decimal("0.0000015"),
        output_price_usd=Decimal("0.0000075"),
        supports_temperature=False,
    )

    # ── xAI Grok ────────────────────────────────────────────────────────
    # Cache-read prices are the "Cached input" column of docs.x.ai/docs/models
    # (< 200k prompt tokens, the tier these input rates are). xAI caches
    # automatically; the backend sends a per-conversation prompt_cache_key so
    # a conversation's turns reach the server holding its cache.
    # Grok 4.7 — xAI's newest flagship (released 2026-09-21), a larger base
    # model (2.1T params, up from 4.6's 1.5T per xAI's announcement) at the
    # same $2/$6 per MTok sticker and 500K context as Grok 4.6. xAI's own
    # announcement (x.ai/news/grok-4-7) makes no mention of any request-
    # parameter changes versus 4.6, and none of the other reasoning-capable
    # Grok entries here (4.6, 4.5, 4.20-reasoning) reject `temperature`, so no
    # supports_temperature override is added.
    GROK_4_7 = ModelConfig(
        provider="x-ai",
        api_name="grok-4.7",
        input_price_usd=Decimal("0.000002"),
        output_price_usd=Decimal("0.000006"),
        cache_read_price_usd=Decimal("0.0000005"),
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
    )
    GROK_4_6 = ModelConfig(
        provider="x-ai",
        api_name="grok-4.6",
        input_price_usd=Decimal("0.000002"),
        output_price_usd=Decimal("0.000006"),
        cache_read_price_usd=Decimal("0.0000005"),
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
    )
    GROK_4_5 = ModelConfig(
        provider="x-ai",
        api_name="grok-4.5",
        input_price_usd=Decimal("0.000002"),
        output_price_usd=Decimal("0.000006"),
        cache_read_price_usd=Decimal("0.0000003"),
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
    )
    GROK_4_3 = ModelConfig(
        provider="x-ai",
        api_name="grok-4.3",
        input_price_usd=Decimal("0.00000125"),
        output_price_usd=Decimal("0.0000025"),
        cache_read_price_usd=Decimal("0.0000002"),
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
    )
    # ── xAI models retired on 2026-05-15 ────────────────────────────────
    # xAI retired these slugs (docs.x.ai/developers/migration/may-15-retirement)
    # but still ACCEPTS them: each is silently redirected to a live model, and
    # every redirected request is billed at grok-4.3's rate regardless of the
    # name sent. They are kept registered so older SDK versions keep working
    # (the current SDK no longer offers them), but they must be priced at what
    # xAI actually charges — $1.25/$2.50 per MTok — or the gateway eats the
    # difference. They were previously priced at their pre-retirement rates,
    # which undercharged grok-4-fast by 6.25x on input and 5x on output.
    # Remove once no client sends them.
    # -> grok-4.3 (low reasoning effort)
    GROK_4 = ModelConfig(
        provider="x-ai",
        api_name="grok-4",
        input_price_usd=_XAI_RETIRED_INPUT_USD,
        output_price_usd=_XAI_RETIRED_OUTPUT_USD,
        cache_read_price_usd=_XAI_RETIRED_CACHE_READ_USD,
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
        supports_image_inputs=False,
    )
    # -> grok-4.3 (low reasoning effort)
    GROK_4_FAST = ModelConfig(
        provider="x-ai",
        api_name="grok-4-fast",
        input_price_usd=_XAI_RETIRED_INPUT_USD,
        output_price_usd=_XAI_RETIRED_OUTPUT_USD,
        cache_read_price_usd=_XAI_RETIRED_CACHE_READ_USD,
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
    )
    # -> grok-4.3 (low reasoning effort)
    GROK_4_1_FAST = ModelConfig(
        provider="x-ai",
        api_name="grok-4-1-fast",
        input_price_usd=_XAI_RETIRED_INPUT_USD,
        output_price_usd=_XAI_RETIRED_OUTPUT_USD,
        cache_read_price_usd=_XAI_RETIRED_CACHE_READ_USD,
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
    )
    # -> grok-4.3 (reasoning effort "none")
    GROK_4_1_FAST_NON_REASONING = ModelConfig(
        provider="x-ai",
        api_name="grok-4-1-fast-non-reasoning",
        input_price_usd=_XAI_RETIRED_INPUT_USD,
        output_price_usd=_XAI_RETIRED_OUTPUT_USD,
        cache_read_price_usd=_XAI_RETIRED_CACHE_READ_USD,
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
    )
    GROK_4_20_REASONING = ModelConfig(
        provider="x-ai",
        api_name="grok-4.20-reasoning",
        input_price_usd=Decimal("0.000002"),
        output_price_usd=Decimal("0.000006"),
        cache_read_price_usd=Decimal("0.0000002"),
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
    )
    GROK_4_20_NON_REASONING = ModelConfig(
        provider="x-ai",
        api_name="grok-4.20-non-reasoning",
        input_price_usd=Decimal("0.000002"),
        output_price_usd=Decimal("0.000006"),
        cache_read_price_usd=Decimal("0.0000002"),
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
    )
    # Retired 2026-05-15 -> grok-build-0.1, billed at grok-4.3's rate. See the
    # retired-slug note above.
    GROK_CODE_FAST_1 = ModelConfig(
        provider="x-ai",
        api_name="grok-code-fast-1",
        input_price_usd=_XAI_RETIRED_INPUT_USD,
        output_price_usd=_XAI_RETIRED_OUTPUT_USD,
        cache_read_price_usd=_XAI_RETIRED_CACHE_READ_USD,
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
        supports_image_inputs=False,
    )
    # Image generation via xAI's OpenAI-compatible /images/generations endpoint.
    # grok-2-image-1212 was retired in February 2026; grok-imagine-image is its
    # current replacement and returns hosted URLs that the gateway fetches and
    # inlines. Billed at a flat $0.02 per generated image; token prices unused.
    GROK_2_IMAGE = ModelConfig(
        provider="x-ai",
        api_name="grok-imagine-image",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.02"),
        image_response_format="url",
        image_aspect_ratios=_GROK_IMAGE_ASPECT_RATIOS,
    )
    # Grok Imagine Image 2.0 — xAI's newer, higher-quality image model
    # (released ~2026-08-11), offered alongside grok-imagine-image rather than
    # replacing it (xAI's own pricing page lists both with no deprecation
    # notice on the older one). Same hosted-URL response shape as
    # grok-imagine-image. xAI bills two quality tiers, $0.04/image at low/1K
    # and $0.08/image at medium/2K (docs.x.ai pricing page); the gateway has
    # no per-request quality selector yet, so this is registered at the
    # low/1K (default) tier price.
    GROK_IMAGINE_IMAGE_2_0 = ModelConfig(
        provider="x-ai",
        api_name="grok-imagine-image-2.0",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.04"),
        image_response_format="url",
        image_aspect_ratios=_GROK_IMAGE_ASPECT_RATIOS,
    )

    # ── ByteDance (BytePlus ModelArk, OpenAI-compatible) ────────────────
    SEED_1_6 = ModelConfig(
        provider="bytedance",
        api_name="seed-1-6-250615",
        input_price_usd=Decimal("0.0000008"),
        output_price_usd=Decimal("0.000008"),
    )
    SEED_1_8 = ModelConfig(
        provider="bytedance",
        api_name="seed-1-8-251228",
        input_price_usd=Decimal("0.0000008"),
        output_price_usd=Decimal("0.000008"),
    )
    SEED_2_0_LITE = ModelConfig(
        provider="bytedance",
        api_name="seed-2-0-lite-260228",
        input_price_usd=Decimal("0.0000004"),
        output_price_usd=Decimal("0.0000016"),
    )
    # Dola Seed 2.0 Mini uncensored deployment. The 128K context endpoint uses
    # the lower billing tier: $0.0001/K input and $0.0004/K output.
    DOLA_SEED_2_0_MINI = ModelConfig(
        provider="bytedance",
        api_name="ep-20260624214211-j4vhk",
        input_price_usd=Decimal("0.0000001"),
        output_price_usd=Decimal("0.0000004"),
    )
    DEEPSEEK_V4_FLASH = ModelConfig(
        provider="bytedance",
        api_name="deepseek-v4-flash-260425",
        input_price_usd=Decimal("0.00000014"),
        output_price_usd=Decimal("0.00000028"),
    )
    # Seedream 5.5 (ModelArk dola-seedream-5-5-261028) image generation via a
    # ModelArk deployment endpoint. Returns hosted URLs (fetched and inlined by
    # the gateway), takes up to 10 references, and has its own param set (see
    # ``_SEEDREAM_5_5_IMAGE_PARAMS``).
    #
    # BytePlus bills it by output pixel count (ModelArk pricing page):
    # $0.020/image at <= 2,601,123.84 px (1536^2 x 1.05^2, "1.5K"), $0.035 at
    # <= 4,624,220.16 px (2048^2 x 1.05^2, "2K"), $0.079 above (up to 2880^2),
    # plus $0.008 per input image. Every size in the 1.5K / 2K tables sits
    # under its tier's line. The $0.079 band has no ``size`` keyword (presets
    # are 1K / 1.5K / 2K only), so it is not offered as a tier.
    SEEDREAM_5_5 = ModelConfig(
        provider="bytedance",
        api_name="ep-20261209011115-zkd28",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.02"),
        per_reference_image_price_usd=Decimal("0.008"),
        image_response_format="url",
        image_send_n=False,
        image_supports_reference=True,
        image_extra_params=_SEEDREAM_5_5_IMAGE_PARAMS,
        image_aspect_ratios=_BYTEDANCE_1_5K_ASPECT_SIZES,
        image_aspect_ratio_param="size",
        image_resolutions={
            "1.5K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.02"),
                aspect_ratios=_BYTEDANCE_1_5K_ASPECT_SIZES,
                extra_params={"size": "1.5K"},
            ),
            "2K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.035"),
                aspect_ratios=_BYTEDANCE_2K_ASPECT_SIZES,
                extra_params={"size": "2K"},
            ),
        },
        image_default_resolution="1.5K",
    )
    # Seedream 4.0 image generation via ModelArk's OpenAI-compatible
    # /images/generations endpoint. Billed at a flat $0.03 per generated image;
    # token prices unused.
    SEEDREAM_4_0 = ModelConfig(
        provider="bytedance",
        api_name="seedream-4-0-250828",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.03"),
        image_supports_reference=True,
        image_aspect_ratios=_BYTEDANCE_2K_ASPECT_SIZES,
        image_aspect_ratio_param="size",
    )
    # Seedream 5.0 Lite image generation via a ModelArk deployment endpoint.
    # Seedream 5.0 Lite image generation via a ModelArk deployment endpoint
    # (api_name "ep-…"). Like Seedance it returns hosted URLs (fetched and inlined
    # by the gateway) and takes the shared ep- deployment params. Billed per image.
    SEEDREAM_5_0_LITE = ModelConfig(
        provider="bytedance",
        api_name="ep-20260624213657-7zc5n",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.035"),
        image_response_format="url",
        image_send_n=False,
        image_supports_reference=True,
        image_extra_params=_BYTEDANCE_EP_IMAGE_PARAMS,
        image_aspect_ratios=_BYTEDANCE_2K_ASPECT_SIZES,
        image_aspect_ratio_param="size",
    )
    # Seedance 4.5 image generation via a ModelArk deployment endpoint.
    # Returns hosted URLs (fetched and inlined by the gateway) and takes the
    # shared ep- deployment params. Billed per image.
    SEEDANCE_4_5 = ModelConfig(
        provider="bytedance",
        api_name="ep-20260624042612-7dxcv",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.05"),
        image_response_format="url",
        image_send_n=False,
        image_supports_reference=True,
        image_extra_params=_BYTEDANCE_EP_IMAGE_PARAMS,
        image_aspect_ratios=_BYTEDANCE_2K_ASPECT_SIZES,
        image_aspect_ratio_param="size",
    )
    # Seedance 5.0 (ModelArk "Seedream 5.0 pro") image generation via a
    # ModelArk deployment endpoint. Returns hosted URLs (fetched and inlined by
    # the gateway). Unlike the other ep- models it rejects
    # sequential_image_generation, so it takes its own param set.
    #
    # BytePlus bills it by output pixel count (ModelArk pricing page, model
    # dola-seedream-5-0-pro-260628): $0.045/image at <= 2.61 MP ("1.5K or
    # lower"), $0.09 above. It is the only registered image model with such a
    # split (Seedream 4.5 / 5.0 Lite cannot render below 2560x1440 at all), so
    # it is the only one with resolution tiers: "1.5K" (~2.4 MP, the default)
    # and "2K" (~4.2 MP, what the gateway used to pin for every request at the
    # $0.09 rate). ``size`` comes from the tier: the bare keyword on the auto
    # path, an explicit WxH from the tier's table when a ratio is picked.
    SEEDANCE_5_0 = ModelConfig(
        provider="bytedance",
        api_name="ep-20260803211347-hq9k8",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.045"),
        image_response_format="url",
        image_send_n=False,
        image_supports_reference=True,
        image_extra_params=_SEEDANCE_5_IMAGE_PARAMS,
        image_aspect_ratios=_BYTEDANCE_1_5K_ASPECT_SIZES,
        image_aspect_ratio_param="size",
        image_resolutions={
            "1.5K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.045"),
                aspect_ratios=_BYTEDANCE_1_5K_ASPECT_SIZES,
                extra_params={"size": "1.5K"},
            ),
            "2K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.09"),
                aspect_ratios=_BYTEDANCE_2K_ASPECT_SIZES,
                extra_params={"size": "2K"},
            ),
        },
        image_default_resolution="1.5K",
    )

    # ── OpenRouter (OpenAI-compatible) ──────────────────────────────────
    # Cache-read prices are each endpoint's ``input_cache_read`` in
    # openrouter.ai/api/v1/models/<id>/endpoints (the pinned endpoint's, where
    # one is pinned). None of these endpoints lists an ``input_cache_write``
    # price: they cache automatically and bill a write as ordinary input.
    # Moonshot Kimi K3.2 Flash — Moonshot's first Flash model, on OpenRouter
    # since 2026-12-25. 1M context, text+image+video input. OpenRouter rather
    # than the wired Moonshot client because Moonshot's own API is still
    # sales-gated for this model. Moonshot is its only OpenRouter host, so
    # there is nothing to pin; pin it if more hosts appear once the weights are
    # out. Rate: openrouter.ai/api/v1/models/moonshotai/kimi-k3.2-flash/
    # endpoints, the same as Moonshot's list price. Moonshot fixes temperature,
    # top_p, n and the penalties and wants them omitted (platform.kimi.ai/docs/
    # guide/kimi-k3-2-flash-quickstart), although OpenRouter lists temperature
    # as supported, so supports_temperature=False.
    KIMI_K3_2_FLASH = ModelConfig(
        provider="openrouter",
        api_name="moonshotai/kimi-k3.2-flash",
        input_price_usd=Decimal("0.0000003"),
        output_price_usd=Decimal("0.0000012"),
        cache_read_price_usd=Decimal("0.000000006"),
        supports_temperature=False,
    )
    # AionLabs Aion 3.5 — multi-model roleplay/storytelling system built on
    # GLM, released 2026-09-23, 262K context. AionLabs is its only OpenRouter
    # provider, so there is nothing to pin. Rate from openrouter.ai/api/v1/
    # models; the endpoint accepts temperature, tools and reasoning_effort, so
    # no supports_temperature override is needed.
    AION_3_5 = ModelConfig(
        provider="openrouter",
        api_name="aion-labs/aion-3.5",
        input_price_usd=Decimal("0.000003"),
        output_price_usd=Decimal("0.000006"),
        cache_read_price_usd=Decimal("0.00000075"),
    )
    # Amazon Ergo 1.0 — open-weight agentic reasoning MoE (1.1T total / 55B
    # active), released 2026-12-01, 1M context, 131K max output, text only.
    # Pinned to Amazon Bedrock's global endpoint ($1.00 in / $3.00 out per
    # MTok, openrouter.ai/api/v1/models/amazon/ergo-1.0/endpoints); the bare
    # "amazon-bedrock" slug would also match the pricier us endpoint
    # ($1.10 / $3.30), which this rate would under-bill. Bedrock's endpoint
    # lists neither temperature nor top_p among its supported parameters, so
    # supports_temperature=False rather than relying on OpenRouter to drop it.
    ERGO_1_0 = ModelConfig(
        provider="openrouter",
        api_name="amazon/ergo-1.0",
        input_price_usd=Decimal("0.000001"),
        output_price_usd=Decimal("0.000003"),
        cache_read_price_usd=Decimal("0.00000003"),
        supports_temperature=False,
        openrouter_provider="amazon-bedrock/global",
    )
    # DeepSeek V4 Pro 0813, routed through OpenRouter, pinned to Relace
    # (relace/fp4): $0.55 in / $2.00 out / $0.30 cache read per MTok, from
    # openrouter.ai/api/v1/models/deepseek/deepseek-v4-pro-0813/endpoints.
    # Together, the previous pin, no longer serves this model. OpenRouter's
    # usage.cost is billed when present; these rates are the fallback.
    DEEPSEEK_V4_PRO = ModelConfig(
        provider="openrouter",
        api_name="deepseek/deepseek-v4-pro-0813",
        input_price_usd=Decimal("0.00000055"),
        output_price_usd=Decimal("0.000002"),
        cache_read_price_usd=Decimal("0.0000003"),
        openrouter_provider="relace",
    )
    # Tencent Hy4 — the release of Hy4 Preview (2026-11-04), 1,048,576-token
    # context, text+image input. Replaces Hy4 Preview, whose OpenRouter
    # endpoints are gone, so the hy4-preview names resolve here. Unpinned:
    # sorted by price, Tencent's own endpoint (currently 50% off) comes first.
    # These rates are DeepInfra/Together's undiscounted $0.834/$2.501/$0.042
    # per MTok (openrouter.ai/api/v1/models/tencent/hy4/endpoints), so the
    # fallback never under-bills whichever endpoint served the request;
    # OpenRouter's usage.cost is billed when present.
    HY4 = ModelConfig(
        provider="openrouter",
        api_name="tencent/hy4",
        input_price_usd=Decimal("0.000000834"),
        output_price_usd=Decimal("0.000002501"),
        cache_read_price_usd=Decimal("0.000000042"),
    )
    # Tencent Hy4.1 Flash — successor to Hy4 Flash, released 2026-12-24 at the
    # same price. 1M context, text+image input. Unpinned: sorted by price,
    # Tencent's own endpoint (currently 50% off) comes first. Rates are the
    # highest endpoint's (DeepInfra, $0.07 in / $0.281 out / $0.003 cache read
    # per MTok, openrouter.ai/api/v1/models/tencent/hy4.1-flash/endpoints), so
    # the fallback never under-bills. Both endpoints list temperature and
    # `reasoning` (efforts "high" and "none"), so no overrides.
    HY4_1_FLASH = ModelConfig(
        provider="openrouter",
        api_name="tencent/hy4.1-flash",
        input_price_usd=Decimal("0.00000007"),
        output_price_usd=Decimal("0.000000281"),
        cache_read_price_usd=Decimal("0.000000003"),
    )
    # Tencent Hy4 Flash — the low-cost Hy4 variant (~1/4 of the parameters),
    # released 2026-11-16, 1M context, text+image input. Replaces Hy3, which
    # OpenRouter no longer serves (404 "no provider serves this model
    # anymore"), so the hy3 names resolve here. Unpinned: sorted by price.
    # Rates are the highest endpoint's (Tencent/DeepInfra/Fireworks, $0.07 in
    # / $0.281 out / $0.003 cache read per MTok, openrouter.ai/api/v1/models/
    # tencent/hy4-flash/endpoints), so the fallback never under-bills.
    # Every endpoint lists temperature and `reasoning`, so no overrides.
    HY4_FLASH = ModelConfig(
        provider="openrouter",
        api_name="tencent/hy4-flash",
        input_price_usd=Decimal("0.00000007"),
        output_price_usd=Decimal("0.000000281"),
        cache_read_price_usd=Decimal("0.000000003"),
    )
    # Nous no longer serves Hermes 4 through Nous Portal, so it routes through
    # its canonical OpenRouter slug and uses OpenRouter list pricing. Only the
    # 405B is served — OpenRouter has delisted hermes-4-70b. A model's pricing
    # page outlives its endpoints, so check /api/v1/models for availability
    # rather than trusting a quoted rate.
    HERMES_4_405B = ModelConfig(
        provider="openrouter",
        api_name="nousresearch/hermes-4-405b",
        input_price_usd=Decimal("0.000001"),
        output_price_usd=Decimal("0.000003"),
        cache_read_price_usd=Decimal("0.0000002"),
    )
    # ── Z.ai (Model API, OpenAI-compatible) ─────────────────────────────
    # GLM-5.2 is served via a BytePlus ModelArk deployment endpoint (api_name
    # "ep-…") rather than Z.ai's own API — same model, same per-1M-token
    # pricing ($1.40 input, $4.40 output), routed through the bytedance client.
    GLM_5_2 = ModelConfig(
        provider="bytedance",
        api_name="ep-20260803211658-fwpzs",
        input_price_usd=Decimal("0.0000014"),
        output_price_usd=Decimal("0.0000044"),
    )
    # GLM-Image uses Z.ai's image endpoint and is billed per generated image.
    # Z.ai returns hosted URLs only (fetched and inlined by the gateway) and
    # documents neither ``n`` nor ``response_format``, so both are omitted.
    GLM_IMAGE = ModelConfig(
        provider="zai",
        api_name="glm-image",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.015"),
        image_response_format=None,
        image_send_n=False,
        image_aspect_ratios={
            "1:1": "1280x1280",
            "3:2": "1568x1056",
            "2:3": "1056x1568",
            "4:3": "1472x1088",
            "3:4": "1088x1472",
            "16:9": "1728x960",
            "9:16": "960x1728",
        },
        image_aspect_ratio_param="size",
    )

    # ── Refuseless (OpenAI-compatible) ──────────────────────────────────
    # GLM-5.4 abliterated — Z.ai's GLM-5.4 with refusals removed from the
    # weights, on Refuseless since 2026-12-23. 1M-token context, 131k max
    # output, FP8. $1.20 in / $2.20 out per MTok, as refuseless.com/pricing
    # lists it with no discount ($0.16 cached input is not modelled: cached
    # tokens bill at the full input rate). It always thinks, at low, high or
    # max effort. Refuseless does not say whether it takes temperature and no
    # live request has been made yet, so it is omitted.
    GLM_5_4_ABLITERATED = ModelConfig(
        provider="refuseless",
        api_name="glm-5.4-abliterated",
        input_price_usd=Decimal("0.0000012"),
        output_price_usd=Decimal("0.0000022"),
        supports_temperature=False,
    )

    # Qwen4 35B abliterated — open-weight Qwen4 35B with refusals removed from
    # the weights. 1M-token context, 131k max output, BF16 on Refuseless's own
    # servers. $0.05 in / $0.16 out per MTok, as refuseless.com/models lists
    # it ($0.0075 cached input is not modelled: cached tokens bill at the full
    # input rate). Refuseless lists no parameter restrictions for it, so it
    # keeps temperature like the DeepSeek rows below.
    QWEN4_35B_ABLITERATED = ModelConfig(
        provider="refuseless",
        api_name="qwen4-35b-abliterated",
        input_price_usd=Decimal("0.00000005"),
        output_price_usd=Decimal("0.00000016"),
    )

    # DeepSeek V4.1 Flash abliterated, fast serving.
    DEEPSEEK_V4_1_FLASH_ABLITERATED_FAST = ModelConfig(
        provider="refuseless",
        api_name="deepseek-v4.1-flash-abliterated-fast",
        input_price_usd=Decimal("0.00000012"),
        output_price_usd=Decimal("0.00000045"),
    )

    # DeepSeek V4.1 Flash abliterated.
    DEEPSEEK_V4_1_FLASH_ABLITERATED_REFUSELESS = ModelConfig(
        provider="refuseless",
        api_name="deepseek-v4.1-flash-abliterated",
        input_price_usd=Decimal("0.0000003"),
        output_price_usd=Decimal("0.0000012"),
    )

    # Kimi K3.1 Pro abliterated — Moonshot's open-weight multimodal reasoning
    # model (1M context) with refusals removed from the weights. It replaces
    # stock Kimi K3.1 Pro (Moonshot's own API): every kimi-k3.1-pro alias
    # resolves here. $1.50 in / $3.00 out per MTok, as refuseless.com/models
    # lists it; that is a preview price 40% under its $2.50 / $5.00 list
    # rate, so re-check it, or this under-bills once the preview ends.
    # Moonshot fixes temperature, top_p, n and the penalties on K3.1 Pro and
    # requires them omitted; the abliterated weights keep that behaviour, so
    # supports_temperature=False.
    KIMI_K3_1_PRO_ABLITERATED = ModelConfig(
        provider="refuseless",
        api_name="kimi-k3.1-pro-abliterated",
        input_price_usd=Decimal("0.0000015"),
        output_price_usd=Decimal("0.000003"),
        supports_temperature=False,
    )

    # ── NEAR AI (NEAR AI Cloud, OpenAI-compatible) ──────────────────────
    # DeepSeek V4.1 Flash, NEAR's 2026-12-14 snapshot with refusals removed
    # (abliterated), listed on NEAR AI Cloud since 2026-12-17. It is the
    # successor checkpoint of the 1017 model below, on the same vLLM serving:
    # 1M-token context, tools, reasoning, image input. Same rate as 1017 on
    # cloud-api.near.ai/v1/model/list: $0.30 input, $1.20 output per 1M
    # tokens. The listing names no sampling parameters and no live request
    # has been made against this checkpoint yet, so temperature is omitted
    # (supports_temperature=False) per the undocumented-model rule.
    DEEPSEEK_V4_1_FLASH_1214_ABLITERATED = ModelConfig(
        provider="nearai",
        api_name="deepseek-ai/DeepSeek-V4.1-Flash-1214-abliterated",
        input_price_usd=Decimal("0.0000003"),
        output_price_usd=Decimal("0.0000012"),
        supports_temperature=False,
    )

    # DeepSeek V4.1 Flash, NEAR's 2026-10-17 snapshot with refusals removed
    # from the weights (abliterated), served from NEAR's TEE infrastructure.
    # 1M-token context, tools, and a reasoning model (thinking arrives in
    # `reasoning_content`, counted in reasoning_tokens). Takes image input:
    # NEAR's description says text only, but /v1/models lists image input and
    # a test image was read correctly. Rate from cloud-api.near.ai/v1/models:
    # $0.30 input, $1.20 output per 1M tokens. /v1/models lists no sampling
    # parameters, but temperature 0, tools and streamed usage were confirmed
    # against the live API, so no restriction flags.
    DEEPSEEK_V4_1_FLASH_ABLITERATED = ModelConfig(
        provider="nearai",
        api_name="deepseek-ai/DeepSeek-V4.1-Flash-1017-abliterated",
        input_price_usd=Decimal("0.0000003"),
        output_price_usd=Decimal("0.0000012"),
    )

    # ── abliteration.ai (OpenAI-compatible) ─────────────────────────────
    # Abliterated Large v2: 1M-token context, text input, a reasoning model
    # (thinking arrives in `reasoning`, counted in reasoning_tokens). Prices
    # from abliteration.ai/pricing and its /v1/models: $3.00 input, $5.00
    # output per 1M tokens. /v1/models lists temperature among the supported
    # sampling parameters (0-2), and temperature 0, tools and streamed usage
    # were confirmed against the live API, so no restriction flags.
    ABLITERATED_LARGE_V2 = ModelConfig(
        provider="abliteration",
        api_name="abliterated-model-large-v2",
        input_price_usd=Decimal("0.000003"),
        output_price_usd=Decimal("0.000005"),
    )

    # ── WaveSpeed (async prediction API) ────────────────────────────────
    # Muse Image 2 — Meta's image model (released 2026-12-16), served through
    # WaveSpeed's `meta/muse-image-2` endpoints: text-to-image, and edit with
    # 1-10 images in `images`. Priced from WaveSpeed's model pages: a flat
    # $0.011 per image at 1k or 2k, "however many images you send", so input
    # images are not billed. WaveSpeed's `resolution` field is exposed as
    # tiers; omitted means 2K (WaveSpeed's default), which costs the same as
    # 1K. Output is lossless PNG (WaveSpeed's default is JPEG). No seed or
    # prompt-rewriting field is exposed on these endpoints.
    MUSE_IMAGE_2 = ModelConfig(
        provider="wavespeed",
        api_name="meta/muse-image-2/text-to-image",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.011"),
        image_response_format=None,
        image_send_n=False,
        image_supports_reference=True,
        image_edit_model="meta/muse-image-2/edit",
        image_max_references=10,
        image_extra_params={"output_format": "png"},
        image_aspect_ratios=_WAVESPEED_MUSE_IMAGE_2_ASPECT_RATIOS,
        image_resolutions={
            "1K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.011"),
                aspect_ratios=_WAVESPEED_MUSE_IMAGE_2_ASPECT_RATIOS,
                extra_params={"resolution": "1k"},
            ),
            "2K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.011"),
                aspect_ratios=_WAVESPEED_MUSE_IMAGE_2_ASPECT_RATIOS,
                extra_params={"resolution": "2k"},
            ),
        },
        image_default_resolution="2K",
    )
    # Krea 3 — Krea's image editing model, served through WaveSpeed as two
    # model endpoints (text-to-image, and edit with 1-8 references). Every
    # request runs the quality variant ("berry", not the faster "jam") at
    # reasoning_level "medium" ("high" is not offered on WaveSpeed); neither
    # choice changes the price. WaveSpeed's published billing formula is
    # $0.03 x output megapixels x (1 + reference count), with an omitted
    # `size` billed as 1024*1024, so references are priced per tier at the
    # tier's output price: 1K $0.03 + $0.03/ref, 2K $0.12 + $0.12/ref. 1K
    # omits `size` when no ratio is asked for (text-to-image defaults to
    # 1024*1024; edits keep the first reference's framing); 2K has no such
    # automatic mode, so without a ratio it is square.
    KREA_3 = ModelConfig(
        provider="wavespeed",
        api_name="krea/v3/text-to-image",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.03"),
        image_response_format=None,
        image_send_n=False,
        image_supports_reference=True,
        image_edit_model="krea/v3/edit",
        image_max_references=8,
        per_reference_image_price_usd=Decimal("0.03"),
        image_extra_params={"model": "berry", "reasoning_level": "medium"},
        image_aspect_ratios=_WAVESPEED_KREA_1K_SIZES,
        image_aspect_ratio_param="size",
        image_resolutions={
            "1K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.03"),
                aspect_ratios=_WAVESPEED_KREA_1K_SIZES,
                per_reference_image_price_usd=Decimal("0.03"),
            ),
            "2K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.12"),
                aspect_ratios=_WAVESPEED_KREA_2K_SIZES,
                extra_params={"size": "2048*2048"},
                per_reference_image_price_usd=Decimal("0.12"),
            ),
        },
        image_default_resolution="1K",
    )
    # Qwen Image 3.5 — Alibaba's successor to Qwen Image 3.0 Pro (released
    # 2026-12-30), served through WaveSpeed's `alibaba/qwen-image-3.5`
    # endpoints: text-to-image, and edit with 1-10 images in `images`. Priced
    # from WaveSpeed's model pages: $0.012 per 1k image, $0.024 per 2k image,
    # plus $0.008 per input image on edits at either tier. WaveSpeed bills by
    # its `resolution` field, so it is exposed as tiers; omitted means 1k.
    # `background` and `consistent_edit` are left at WaveSpeed's defaults.
    QWEN_IMAGE_3_5 = ModelConfig(
        provider="wavespeed",
        api_name="alibaba/qwen-image-3.5/text-to-image",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.012"),
        image_response_format=None,
        image_send_n=False,
        image_supports_reference=True,
        image_edit_model="alibaba/qwen-image-3.5/edit",
        image_max_references=10,
        per_reference_image_price_usd=Decimal("0.008"),
        image_extra_params={"enable_prompt_expansion": False},
        image_aspect_ratios=_WAVESPEED_QWEN_IMAGE_ASPECT_RATIOS,
        image_resolutions={
            "1K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.012"),
                aspect_ratios=_WAVESPEED_QWEN_IMAGE_ASPECT_RATIOS,
                extra_params={"resolution": "1k"},
            ),
            "2K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.024"),
                aspect_ratios=_WAVESPEED_QWEN_IMAGE_ASPECT_RATIOS,
                extra_params={"resolution": "2k"},
            ),
        },
        image_default_resolution="1K",
    )
    # Qwen Image 3.0 Pro — Alibaba's previous flagship image model, served through
    # WaveSpeed rather than Alibaba Cloud Model Studio. WaveSpeed exposes it as
    # two model endpoints, text-to-image and edit (1-3 reference images), both
    # run as async predictions the gateway submits and polls (see
    # image_generation._generate_wavespeed). One image per prediction, so `n`
    # is not sent. Priced from WaveSpeed's model pages: $0.04 per 1k image,
    # $0.075 per 2k image, plus $0.003 per input image on edits. WaveSpeed's
    # `resolution` field ("1k" / "2k") is what it bills by, so it is exposed as
    # resolution tiers; omitted means 1k.
    QWEN_IMAGE_3_0_PRO = ModelConfig(
        provider="wavespeed",
        api_name="alibaba/qwen-image-3.0-pro/text-to-image",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.04"),
        image_response_format=None,
        image_send_n=False,
        image_supports_reference=True,
        image_edit_model="alibaba/qwen-image-3.0-pro/edit",
        image_max_references=3,
        per_reference_image_price_usd=Decimal("0.003"),
        image_extra_params={"enable_prompt_expansion": False},
        image_aspect_ratios=_WAVESPEED_QWEN_IMAGE_ASPECT_RATIOS,
        image_resolutions={
            "1K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.04"),
                aspect_ratios=_WAVESPEED_QWEN_IMAGE_ASPECT_RATIOS,
                extra_params={"resolution": "1k"},
            ),
            "2K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.075"),
                aspect_ratios=_WAVESPEED_QWEN_IMAGE_ASPECT_RATIOS,
                extra_params={"resolution": "2k"},
            ),
        },
        image_default_resolution="1K",
    )
    # MiniMax H3 Image — served through WaveSpeed's `minimax/h3-image`
    # endpoints. Two endpoints, text-to-image and edit (1-16 reference images; the gateway forwards at
    # most 10). Priced from WaveSpeed's model pages: $0.03 per image at 1k or
    # 2k, $0.09 at 4k, plus $0.008 per input image on edits at any tier.
    # WaveSpeed's `resolution` field is what it bills by, so it is exposed as
    # resolution tiers; omitted means 2K, which costs the same as 1K. Output
    # is lossless PNG (also WaveSpeed's default). No seed or prompt rewriting
    # field is exposed on these endpoints.
    MINIMAX_H3_IMAGE = ModelConfig(
        provider="wavespeed",
        api_name="minimax/h3-image/text-to-image",
        input_price_usd=Decimal("0"),
        output_price_usd=Decimal("0"),
        image_generation=True,
        per_image_price_usd=Decimal("0.03"),
        image_response_format=None,
        image_send_n=False,
        image_supports_reference=True,
        image_edit_model="minimax/h3-image/edit",
        image_max_references=10,
        per_reference_image_price_usd=Decimal("0.008"),
        image_extra_params={"output_format": "png"},
        image_aspect_ratios=_WAVESPEED_MINIMAX_H3_ASPECT_RATIOS,
        image_resolutions={
            "1K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.03"),
                aspect_ratios=_WAVESPEED_MINIMAX_H3_ASPECT_RATIOS,
                extra_params={"resolution": "1k"},
            ),
            "2K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.03"),
                aspect_ratios=_WAVESPEED_MINIMAX_H3_ASPECT_RATIOS,
                extra_params={"resolution": "2k"},
            ),
            "4K": ImageResolutionTier(
                per_image_price_usd=Decimal("0.09"),
                aspect_ratios=_WAVESPEED_MINIMAX_H3_ASPECT_RATIOS,
                extra_params={"resolution": "4k"},
            ),
        },
        image_default_resolution="2K",
    )

    # ── Legacy models (not in current SDK — retained for older SDK versions) ──
    # grok-3 was retired on 2026-05-15 alongside the slugs above and is
    # redirected to grok-4.3 (reasoning effort "none"), billed at grok-4.3's
    # rate. grok-3-mini is not named in that notice but is no longer offered on
    # xAI's models page, so it is priced the same way rather than at its old
    # rate. See the retired-slug note above.
    GROK_3_MINI = ModelConfig(
        provider="x-ai",
        api_name="grok-3-mini",
        input_price_usd=_XAI_RETIRED_INPUT_USD,
        output_price_usd=_XAI_RETIRED_OUTPUT_USD,
        cache_read_price_usd=_XAI_RETIRED_CACHE_READ_USD,
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
        supports_image_inputs=False,
    )
    GROK_3 = ModelConfig(
        provider="x-ai",
        api_name="grok-3-latest",
        input_price_usd=_XAI_RETIRED_INPUT_USD,
        output_price_usd=_XAI_RETIRED_OUTPUT_USD,
        cache_read_price_usd=_XAI_RETIRED_CACHE_READ_USD,
        long_context_threshold=_XAI_LONG_CONTEXT_THRESHOLD,
        long_context_multiplier=_XAI_LONG_CONTEXT_MULTIPLIER,
    )


# Canonical lookup: user-facing model name → SupportedModel
# The "user-facing name" is what callers pass in the `model` field of requests.
_MODEL_LOOKUP: dict[str, SupportedModel] = {
    # OpenAI
    "gpt-4.1-2025-04-14": SupportedModel.GPT_4_1,
    "gpt-4.1": SupportedModel.GPT_4_1,
    "gpt-4.1-mini": SupportedModel.GPT_4_1_MINI,
    "gpt-4.1-mini-2025-04-14": SupportedModel.GPT_4_1_MINI,
    "gpt-4.1-nano": SupportedModel.GPT_4_1_NANO,
    "gpt-4.1-nano-2025-04-14": SupportedModel.GPT_4_1_NANO,
    "o3": SupportedModel.O3,
    "o3-2025-04-16": SupportedModel.O3,
    "o4-mini": SupportedModel.O4_MINI,
    "gpt-5": SupportedModel.GPT_5,
    "gpt-5-mini": SupportedModel.GPT_5_MINI,
    "gpt-5.2": SupportedModel.GPT_5_2,
    "gpt-5.4": SupportedModel.GPT_5_4,
    "gpt-5.4-mini": SupportedModel.GPT_5_4_MINI,
    "gpt-5.4-nano": SupportedModel.GPT_5_4_NANO,
    "gpt-5.5": SupportedModel.GPT_5_5,
    "gpt-5.6": SupportedModel.GPT_5_6_SOL,
    "gpt-5.6-sol": SupportedModel.GPT_5_6_SOL,
    "gpt-5.6-terra": SupportedModel.GPT_5_6_TERRA,
    "gpt-5.6-luna": SupportedModel.GPT_5_6_LUNA,
    "gpt-6.3-astra": SupportedModel.GPT_6_3_ASTRA,
    "gpt-6-3-astra": SupportedModel.GPT_6_3_ASTRA,
    "gpt-6.2-astra": SupportedModel.GPT_6_2_ASTRA,
    "gpt-6-2-astra": SupportedModel.GPT_6_2_ASTRA,
    "gpt-6.2-sol": SupportedModel.GPT_6_2_SOL,
    "gpt-6-2-sol": SupportedModel.GPT_6_2_SOL,
    "gpt-6-astra": SupportedModel.GPT_6_ASTRA,
    "gpt-6-sol": SupportedModel.GPT_6_SOL,
    "gpt-6-luna": SupportedModel.GPT_6_LUNA,
    "gpt-image-2": SupportedModel.GPT_IMAGE_2,
    "gpt-image-2.6": SupportedModel.GPT_IMAGE_2_6_FLARE,
    "gpt-image-2.6-flare": SupportedModel.GPT_IMAGE_2_6_FLARE,
    "gpt-image-2.6-sunburst": SupportedModel.GPT_IMAGE_2_6_SUNBURST,
    "gpt-image-2.5": SupportedModel.GPT_IMAGE_2_5_FLARE,
    "gpt-image-2.5-flare": SupportedModel.GPT_IMAGE_2_5_FLARE,
    "gpt-image-2.5-flare-2026-09-08": SupportedModel.GPT_IMAGE_2_5_FLARE,
    "gpt-image-2.5-sunburst": SupportedModel.GPT_IMAGE_2_5_SUNBURST,
    "gpt-image-2.5-sunburst-2026-09-08": SupportedModel.GPT_IMAGE_2_5_SUNBURST,
    # Anthropic
    "claude-sonnet-4-5": SupportedModel.CLAUDE_SONNET_4_5,
    "claude-sonnet-4-6": SupportedModel.CLAUDE_SONNET_4_6,
    "claude-sonnet-5-6": SupportedModel.CLAUDE_SONNET_5_6,
    "claude-sonnet-5.6": SupportedModel.CLAUDE_SONNET_5_6,
    "claude-sonnet-5-5": SupportedModel.CLAUDE_SONNET_5_5,
    "claude-sonnet-5.5": SupportedModel.CLAUDE_SONNET_5_5,
    "claude-sonnet-5": SupportedModel.CLAUDE_SONNET_5,
    "claude-haiku-5-5": SupportedModel.CLAUDE_HAIKU_5_5,
    "claude-haiku-5.5": SupportedModel.CLAUDE_HAIKU_5_5,
    "claude-haiku-4-5": SupportedModel.CLAUDE_HAIKU_4_5,
    "claude-opus-4-5": SupportedModel.CLAUDE_OPUS_4_5,
    "claude-opus-4-6": SupportedModel.CLAUDE_OPUS_4_6,
    "claude-opus-4-7": SupportedModel.CLAUDE_OPUS_4_7,
    "claude-opus-4-8": SupportedModel.CLAUDE_OPUS_4_8,
    "claude-opus-5": SupportedModel.CLAUDE_OPUS_5,
    "claude-opus-5-6": SupportedModel.CLAUDE_OPUS_5_6,
    "claude-opus-5.6": SupportedModel.CLAUDE_OPUS_5_6,
    "claude-opus-5-5": SupportedModel.CLAUDE_OPUS_5_5,
    "claude-opus-5.5": SupportedModel.CLAUDE_OPUS_5_5,
    "claude-fable-5": SupportedModel.CLAUDE_FABLE_5,
    "claude-fable-5-2": SupportedModel.CLAUDE_FABLE_5_2,
    "claude-fable-5.2": SupportedModel.CLAUDE_FABLE_5_2,
    "claude-fable-5-1": SupportedModel.CLAUDE_FABLE_5_1,
    "claude-fable-5.1": SupportedModel.CLAUDE_FABLE_5_1,
    # Google
    "gemini-2.5-flash": SupportedModel.GEMINI_2_5_FLASH,
    "gemini-2.5-pro": SupportedModel.GEMINI_2_5_PRO,
    "gemini-2.5-flash-lite": SupportedModel.GEMINI_2_5_FLASH_LITE,
    "gemini-3-flash-preview": SupportedModel.GEMINI_3_FLASH_PREVIEW,
    "gemini-3.1-pro-preview": SupportedModel.GEMINI_3_1_PRO_PREVIEW,
    "gemini-2.5-flash-image": SupportedModel.GEMINI_2_5_FLASH_IMAGE,
    "gemini-3.1-flash-image": SupportedModel.GEMINI_3_1_FLASH_IMAGE,
    "gemini-nano-banana-2.1": SupportedModel.GEMINI_NANO_BANANA_2_1,
    "gemini-nano-banana-2-1": SupportedModel.GEMINI_NANO_BANANA_2_1,
    "gemini-nano-banana-3": SupportedModel.GEMINI_NANO_BANANA_3,
    "gemini-3.5-flash": SupportedModel.GEMINI_3_5_FLASH,
    "gemini-3.5-flash-lite": SupportedModel.GEMINI_3_5_FLASH_LITE,
    "gemini-3.6-flash": SupportedModel.GEMINI_3_6_FLASH,
    "gemini-3.7-flash": SupportedModel.GEMINI_3_7_FLASH,
    "gemini-3.8-flash": SupportedModel.GEMINI_3_8_FLASH,
    "gemini-4-argon": SupportedModel.GEMINI_4_ARGON,
    "gemini-4.0-argon": SupportedModel.GEMINI_4_ARGON,
    "gemini-4-carbon": SupportedModel.GEMINI_4_CARBON,
    "gemini-4.0-carbon": SupportedModel.GEMINI_4_CARBON,
    "gemini-4-neon": SupportedModel.GEMINI_4_NEON,
    "gemini-4.0-neon": SupportedModel.GEMINI_4_NEON,
    "gemini-4-hydrogen": SupportedModel.GEMINI_4_HYDROGEN,
    "gemini-4.0-hydrogen": SupportedModel.GEMINI_4_HYDROGEN,
    "gemini-helium": SupportedModel.GEMINI_HELIUM,
    "gemini-helium-latest": SupportedModel.GEMINI_HELIUM,
    "google/gemini-helium": SupportedModel.GEMINI_HELIUM,
    # xAI
    "grok-4.7": SupportedModel.GROK_4_7,
    "grok-4.6": SupportedModel.GROK_4_6,
    "grok-4.5": SupportedModel.GROK_4_5,
    "grok-4.5-latest": SupportedModel.GROK_4_5,
    "grok-4.3": SupportedModel.GROK_4_3,
    "grok-4": SupportedModel.GROK_4,
    "grok-4-fast": SupportedModel.GROK_4_FAST,
    "grok-4-1-fast": SupportedModel.GROK_4_1_FAST,
    "grok-4.1-fast": SupportedModel.GROK_4_1_FAST,
    "grok-4-1-fast-non-reasoning": SupportedModel.GROK_4_1_FAST_NON_REASONING,
    "grok-4.20-reasoning": SupportedModel.GROK_4_20_REASONING,
    "grok-4.20-non-reasoning": SupportedModel.GROK_4_20_NON_REASONING,
    "grok-code-fast-1": SupportedModel.GROK_CODE_FAST_1,
    "grok-2-image": SupportedModel.GROK_2_IMAGE,
    "grok-2-image-1212": SupportedModel.GROK_2_IMAGE,
    "grok-2-image-latest": SupportedModel.GROK_2_IMAGE,
    "grok-imagine-image": SupportedModel.GROK_2_IMAGE,
    "grok-imagine-image-2026-03-02": SupportedModel.GROK_2_IMAGE,
    "grok-imagine-image-2.0": SupportedModel.GROK_IMAGINE_IMAGE_2_0,
    "grok-imagine-image-2-0": SupportedModel.GROK_IMAGINE_IMAGE_2_0,
    # ByteDance
    "seed-1-6-250615": SupportedModel.SEED_1_6,
    "seed-1.6": SupportedModel.SEED_1_6,
    "seed-1-8-251228": SupportedModel.SEED_1_8,
    "seed-1.8": SupportedModel.SEED_1_8,
    "seed-2-0-lite-260228": SupportedModel.SEED_2_0_LITE,
    "seed-2.0-lite": SupportedModel.SEED_2_0_LITE,
    "dola-seed-2.0-mini": SupportedModel.DOLA_SEED_2_0_MINI,
    "dola-seed-2-0-mini": SupportedModel.DOLA_SEED_2_0_MINI,
    "deepseek-v4-flash-260425": SupportedModel.DEEPSEEK_V4_FLASH,
    "deepseek-v4-flash": SupportedModel.DEEPSEEK_V4_FLASH,
    "seedream-5.5": SupportedModel.SEEDREAM_5_5,
    "seedream-5-5": SupportedModel.SEEDREAM_5_5,
    "dola-seedream-5-5-261028": SupportedModel.SEEDREAM_5_5,
    "ep-20261209011115-zkd28": SupportedModel.SEEDREAM_5_5,
    "seedream-4-0-250828": SupportedModel.SEEDREAM_4_0,
    "seedream-4.0": SupportedModel.SEEDREAM_4_0,
    "seedream-4-0": SupportedModel.SEEDREAM_4_0,
    "seedream-5.0-lite": SupportedModel.SEEDREAM_5_0_LITE,
    "seedream-5-0-lite": SupportedModel.SEEDREAM_5_0_LITE,
    "ep-20260624042612-7dxcv": SupportedModel.SEEDANCE_4_5,
    "seedance-4.5": SupportedModel.SEEDANCE_4_5,
    "seedance-4-5": SupportedModel.SEEDANCE_4_5,
    "ep-20260803211347-hq9k8": SupportedModel.SEEDANCE_5_0,
    "seedance-5.0": SupportedModel.SEEDANCE_5_0,
    "seedance-5-0": SupportedModel.SEEDANCE_5_0,
    # Routed through OpenRouter
    "kimi-k3.2-flash": SupportedModel.KIMI_K3_2_FLASH,
    "kimi-k3-2-flash": SupportedModel.KIMI_K3_2_FLASH,
    "moonshotai/kimi-k3.2-flash": SupportedModel.KIMI_K3_2_FLASH,
    "aion-3.5": SupportedModel.AION_3_5,
    "aion-3-5": SupportedModel.AION_3_5,
    "aion-labs/aion-3.5": SupportedModel.AION_3_5,
    "ergo-1.0": SupportedModel.ERGO_1_0,
    "ergo-1-0": SupportedModel.ERGO_1_0,
    "ergo": SupportedModel.ERGO_1_0,
    "amazon/ergo-1.0": SupportedModel.ERGO_1_0,
    "deepseek-v4-pro": SupportedModel.DEEPSEEK_V4_PRO,
    "deepseek-v4-pro-0813": SupportedModel.DEEPSEEK_V4_PRO,
    "deepseek/deepseek-v4-pro-0813": SupportedModel.DEEPSEEK_V4_PRO,
    # Former ModelArk id
    "deepseek-v4-pro-260425": SupportedModel.DEEPSEEK_V4_PRO,
    "hermes-4-405b": SupportedModel.HERMES_4_405B,
    "nousresearch/hermes-4-405b": SupportedModel.HERMES_4_405B,
    "hy4.1-flash": SupportedModel.HY4_1_FLASH,
    "hy4-1-flash": SupportedModel.HY4_1_FLASH,
    "tencent/hy4.1-flash": SupportedModel.HY4_1_FLASH,
    "hy4-flash": SupportedModel.HY4_FLASH,
    "tencent/hy4-flash": SupportedModel.HY4_FLASH,
    # OpenRouter no longer serves Hy3; its names resolve to Hy4 Flash, its
    # low-cost successor, so older clients' requests keep working.
    "hy3": SupportedModel.HY4_FLASH,
    "tencent/hy3": SupportedModel.HY4_FLASH,
    "tencent/hy3:floor": SupportedModel.HY4_FLASH,
    "hy4": SupportedModel.HY4,
    "tencent/hy4": SupportedModel.HY4,
    # Hy4 Preview has no OpenRouter endpoints left; its names resolve to Hy4.
    "hy4-preview": SupportedModel.HY4,
    "tencent/hy4-preview": SupportedModel.HY4,
    # Z.ai
    "glm-5.2": SupportedModel.GLM_5_2,
    "ep-20260803211658-fwpzs": SupportedModel.GLM_5_2,
    "glm-image": SupportedModel.GLM_IMAGE,
    # Refuseless. The stock kimi-k3.1-pro names resolve to the abliterated
    # model, which replaced Moonshot's.
    "glm-5.4-abliterated": SupportedModel.GLM_5_4_ABLITERATED,
    "glm-5-4-abliterated": SupportedModel.GLM_5_4_ABLITERATED,
    "qwen4-35b-abliterated": SupportedModel.QWEN4_35B_ABLITERATED,
    "qwen-4-35b-abliterated": SupportedModel.QWEN4_35B_ABLITERATED,
    "deepseek-v4.1-flash-abliterated-fast": SupportedModel.DEEPSEEK_V4_1_FLASH_ABLITERATED_FAST,
    "deepseek-v4-1-flash-abliterated-fast": SupportedModel.DEEPSEEK_V4_1_FLASH_ABLITERATED_FAST,
    "deepseek-v4.1-flash-abliterated-refuseless": SupportedModel.DEEPSEEK_V4_1_FLASH_ABLITERATED_REFUSELESS,
    "deepseek-v4-1-flash-abliterated-refuseless": SupportedModel.DEEPSEEK_V4_1_FLASH_ABLITERATED_REFUSELESS,
    "kimi-k3.1-pro-abliterated": SupportedModel.KIMI_K3_1_PRO_ABLITERATED,
    "kimi-k3-1-pro-abliterated": SupportedModel.KIMI_K3_1_PRO_ABLITERATED,
    "moonshotai/kimi-k3.1-pro-abliterated": SupportedModel.KIMI_K3_1_PRO_ABLITERATED,
    "kimi-k3.1-pro": SupportedModel.KIMI_K3_1_PRO_ABLITERATED,
    "kimi-k3-1-pro": SupportedModel.KIMI_K3_1_PRO_ABLITERATED,
    "kimi-3.1-pro": SupportedModel.KIMI_K3_1_PRO_ABLITERATED,
    "moonshotai/kimi-k3.1-pro": SupportedModel.KIMI_K3_1_PRO_ABLITERATED,
    # NEAR AI
    "deepseek-v4.1-flash-1214-abliterated": SupportedModel.DEEPSEEK_V4_1_FLASH_1214_ABLITERATED,
    "deepseek-v4-1-flash-1214-abliterated": SupportedModel.DEEPSEEK_V4_1_FLASH_1214_ABLITERATED,
    "deepseek-ai/deepseek-v4.1-flash-1214-abliterated": SupportedModel.DEEPSEEK_V4_1_FLASH_1214_ABLITERATED,
    "deepseek-v4.1-flash-abliterated": SupportedModel.DEEPSEEK_V4_1_FLASH_ABLITERATED,
    "deepseek-v4-1-flash-abliterated": SupportedModel.DEEPSEEK_V4_1_FLASH_ABLITERATED,
    "deepseek-v4.1-flash-1017-abliterated": SupportedModel.DEEPSEEK_V4_1_FLASH_ABLITERATED,
    "deepseek-ai/deepseek-v4.1-flash-1017-abliterated": SupportedModel.DEEPSEEK_V4_1_FLASH_ABLITERATED,
    # abliteration.ai
    "abliterated-model-large-v2": SupportedModel.ABLITERATED_LARGE_V2,
    "abliterated-large-v2": SupportedModel.ABLITERATED_LARGE_V2,
    "abliteration/abliterated-model-large-v2": SupportedModel.ABLITERATED_LARGE_V2,
    # WaveSpeed
    "muse-image-2": SupportedModel.MUSE_IMAGE_2,
    "muse-image-2.0": SupportedModel.MUSE_IMAGE_2,
    "muse-image-2-0": SupportedModel.MUSE_IMAGE_2,
    "meta/muse-image-2": SupportedModel.MUSE_IMAGE_2,
    "meta/muse-image-2/text-to-image": SupportedModel.MUSE_IMAGE_2,
    "krea-3": SupportedModel.KREA_3,
    "krea-v3": SupportedModel.KREA_3,
    "krea3": SupportedModel.KREA_3,
    "krea/v3": SupportedModel.KREA_3,
    "krea/v3/text-to-image": SupportedModel.KREA_3,
    "qwen-image-3.5": SupportedModel.QWEN_IMAGE_3_5,
    "qwen-image-3-5": SupportedModel.QWEN_IMAGE_3_5,
    "alibaba/qwen-image-3.5": SupportedModel.QWEN_IMAGE_3_5,
    "alibaba/qwen-image-3.5/text-to-image": SupportedModel.QWEN_IMAGE_3_5,
    "qwen-image-3.0-pro": SupportedModel.QWEN_IMAGE_3_0_PRO,
    "qwen-image-3-0-pro": SupportedModel.QWEN_IMAGE_3_0_PRO,
    "qwen-image-3-pro": SupportedModel.QWEN_IMAGE_3_0_PRO,
    "alibaba/qwen-image-3.0-pro": SupportedModel.QWEN_IMAGE_3_0_PRO,
    "alibaba/qwen-image-3.0-pro/text-to-image": SupportedModel.QWEN_IMAGE_3_0_PRO,
    "minimax-h3-image": SupportedModel.MINIMAX_H3_IMAGE,
    "minimax-h3": SupportedModel.MINIMAX_H3_IMAGE,
    "minimax/minimax-h3-image": SupportedModel.MINIMAX_H3_IMAGE,
    "minimax/h3-image": SupportedModel.MINIMAX_H3_IMAGE,
    "minimax/h3-image/text-to-image": SupportedModel.MINIMAX_H3_IMAGE,
    # Legacy — not in current SDK, retained for older SDK versions
    "grok-3-mini-beta": SupportedModel.GROK_3_MINI,  # old beta alias
    "grok-3-mini": SupportedModel.GROK_3_MINI,
    "grok-3-beta": SupportedModel.GROK_3,  # old beta alias
    "grok-3": SupportedModel.GROK_3,
}

# Build the rate card automatically from the enum (for backward compat with util.py)
MODEL_RATE_CARD_USD: dict[str, dict[str, Decimal]] = {}
for _name, _model in _MODEL_LOOKUP.items():
    cfg = _model.value
    MODEL_RATE_CARD_USD[_name] = {
        "input": cfg.input_price_usd,
        "output": cfg.output_price_usd,
    }


def get_model_config(model: str) -> ModelConfig:
    """Look up model config by user-facing name. Raises ValueError if unknown."""
    normalized = model.strip().lower()
    entry = _MODEL_LOOKUP.get(normalized)
    if entry is None:
        supported = sorted(_MODEL_LOOKUP.keys())
        raise ValueError(
            f"Unsupported model: {model!r}. Supported models: {', '.join(supported)}"
        )
    return entry.value


def get_rate_card(model: str) -> dict[str, Decimal]:
    """Return {"input": ..., "output": ...} pricing for a model. Raises on unknown."""
    cfg = get_model_config(model)
    return {"input": cfg.input_price_usd, "output": cfg.output_price_usd}
