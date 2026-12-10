"""Per-request session-cost calculation for x402 settlement.

Converts realized token usage from an LLM response into an OPG smallest-units
integer (what x402 actually charges) plus the equivalent USD figure and the
OPG/USD price used for the conversion.  All three are bundled in
:class:`SessionCost`, embedded on the response under the ``opengradient`` key,
and read back by both the x402 settlement calculator and the OHTTP outer-header
extractor.  This module is the single source of truth for that math.
"""

import logging
from decimal import Decimal, InvalidOperation, ROUND_CEILING

from pydantic import BaseModel, ConfigDict, field_serializer

from tee_gateway.definitions import (
    ASSET_DECIMALS_BY_ADDRESS,
    BASE_MAINNET_OPG_ADDRESS,
)
from tee_gateway.model_registry import (
    WEB_SEARCH_PRICE_USD,
    ModelConfig,
    get_model_config,
)

logger = logging.getLogger("llm_server.dynamic_pricing")

_OPG_DECIMALS = ASSET_DECIMALS_BY_ADDRESS[BASE_MAINNET_OPG_ADDRESS.lower()]


class SessionCost(BaseModel):
    """Settled per-request cost. ``cost_opg`` is what x402 actually charges;
    ``cost_usd`` and ``opg_price_usd`` are reported so clients and relays can
    audit the conversion without re-fetching the price feed.

    All three fields serialize to JSON strings: the OPG integer can exceed JS
    safe-int (2^53) for any non-trivial cost at 18 decimals, and the Decimals
    would lose precision through a float round-trip.
    """

    model_config = ConfigDict(frozen=True)

    cost_opg: int
    cost_usd: Decimal
    opg_price_usd: Decimal

    @field_serializer("cost_opg")
    def _serialize_opg(self, value: int) -> str:
        return str(value)

    @field_serializer("cost_usd", "opg_price_usd")
    def _serialize_decimal(self, value: Decimal) -> str:
        return format(value, "f")


def _input_cost_usd(
    cfg: ModelConfig, in_tok: int, usage: dict
) -> tuple[Decimal, int, int]:
    """USD for a request's input tokens, split by how the provider served them.

    ``prompt_tokens`` counts every input token, cached or not (every provider
    adapter reports it that way; ``anthropic_provider`` adds Anthropic's cache
    counts back into ``prompt_tokens``). ``cache_read_tokens`` of them were served from the
    provider's prompt cache and ``cache_write_tokens`` were written to it;
    each is billed at the model's rate for that, or at the input rate when it
    has none.

    The counts are clamped to ``prompt_tokens`` so a malformed usage object
    can never bill fewer tokens than were sent, or more. Writes are clamped
    ahead of reads because cache writes can cost more than base input (1.25x),
    keeping overflow clamping conservative rather than under-billing.

    Returns ``(input_usd, clamped_read_tokens, clamped_write_tokens)``.
    """
    raw_read = max(0, int(usage.get("cache_read_tokens", 0) or 0))
    raw_write = max(0, int(usage.get("cache_write_tokens", 0) or 0))
    if raw_read + raw_write > in_tok:
        logger.warning(
            "Cache token counts exceed prompt_tokens (read=%d write=%d prompt=%d); clamping",
            raw_read,
            raw_write,
            in_tok,
        )
    write_tok = min(in_tok, raw_write)
    read_tok = min(in_tok - write_tok, raw_read)
    uncached_tok = in_tok - write_tok - read_tok
    read_price = (
        cfg.cache_read_price_usd
        if cfg.cache_read_price_usd is not None
        else cfg.input_price_usd
    )
    write_price = (
        cfg.cache_write_price_usd
        if cfg.cache_write_price_usd is not None
        else cfg.input_price_usd
    )
    input_usd = (
        Decimal(uncached_tok) * cfg.input_price_usd
        + Decimal(read_tok) * read_price
        + Decimal(write_tok) * write_price
    )
    return input_usd, read_tok, write_tok


def compute_session_cost(
    model: str,
    usage: dict,
    image_count: int = 0,
    resolution: str | None = None,
    reference_count: int = 0,
) -> SessionCost | None:
    """Compute the settled cost for a completed inference request.

    Returns the SessionCost pydantic model, or ``None`` on failure.  Predictable
    failures (unknown model, unavailable price) are blocked by the pre-inference
    gate, so anything reaching here is a provider-side error (e.g. missing
    usage) or a transient price-feed outage.  Logging as CRITICAL matches
    ``__main__._session_cost_calculator``'s contract: when this returns None,
    x402's downstream reader will skip settlement and the client is not charged.

    Returns both the OPG integer (what x402 charges) and the equivalent USD —
    derived from the SAME rounded OPG value, not the raw USD math — so the two
    numbers always reconcile via ``cost_usd = cost_opg / 10^decimals * price``.
    """
    # Imported lazily to keep this module free of process-level state at import
    # time (price_feed singleton is registered during app startup, after this
    # module has already been imported transitively via other paths).
    from tee_gateway.price_feed import get_price_feed

    try:
        cfg = get_model_config(model.strip().lower())
        in_tok = max(0, int(usage["prompt_tokens"]))
        out_tok = max(0, int(usage["completion_tokens"]))
        input_usd, read_tok, write_tok = _input_cost_usd(cfg, in_tok, usage)

        # Use exact provider-reported USD cost (OpenRouter usage.cost, xAI
        # usage.cost_in_usd_ticks) when available and positive, falling back
        # to the local registry math otherwise. Image-generation endpoints
        # stay on their flat per-image + reference pricing below.
        images = max(0, int(image_count))
        provider_cost = usage.get("provider_cost_usd")
        resolved_provider_cost: Decimal | None = None
        if (
            provider_cost is not None
            and not isinstance(provider_cost, bool)
            and images == 0
        ):
            try:
                candidate = (
                    provider_cost
                    if isinstance(provider_cost, Decimal)
                    else Decimal(str(provider_cost))
                )
            except (InvalidOperation, ValueError, TypeError):
                logger.warning(
                    "Ignoring malformed provider_cost_usd=%r for %s; falling back to registry",
                    provider_cost,
                    model,
                )
            else:
                if candidate.is_finite() and candidate > 0:
                    resolved_provider_cost = candidate

        if resolved_provider_cost is not None:
            raw_usd = resolved_provider_cost
            cost_source = "provider"
        else:
            if cfg.image_output and cfg.image_output_price_usd is not None:
                # Dual-rate output for Gemini image models: image-modality tokens
                # are billed at image_output_price_usd, text + thinking at
                # output_price_usd. The Google adapter reports completion_tokens =
                # candidates + thoughts and breaks out reasoning_tokens = thoughts.
                reasoning_tok = max(0, int(usage.get("reasoning_tokens", 0) or 0))
                reasoning_tok = min(reasoning_tok, out_tok)
                image_tok = out_tok - reasoning_tok
                token_usd = (
                    input_usd
                    + (Decimal(image_tok) * cfg.image_output_price_usd)
                    + (Decimal(reasoning_tok) * cfg.output_price_usd)
                )
            else:
                token_usd = input_usd + (Decimal(out_tok) * cfg.output_price_usd)

            # Prompt-length pricing tier (e.g. xAI >= 200k at 2x, Claude Haiku 5.5
            # > 100k at 5x). Providers count total prompt tokens including cache
            # reads/writes toward the threshold and scale all token rates uniformly.
            if (
                cfg.long_context_threshold is not None
                and cfg.long_context_multiplier is not None
                and in_tok >= cfg.long_context_threshold
            ):
                token_usd *= cfg.long_context_multiplier

            raw_usd = token_usd
            cost_source = "registry"

        # Image-generation models (xAI Grok, ByteDance Seedream) are billed a flat
        # price per generated image rather than per token; token prices are 0.
        # A model with resolution tiers is billed at the tier the request ran
        # at (``resolution`` was validated before generation, so it resolves).
        tier = cfg.image_tier(resolution)
        per_image = (
            tier.per_image_price_usd if tier is not None else cfg.per_image_price_usd
        )
        image_usd = (
            Decimal(images) * per_image
            if images and per_image is not None
            else Decimal(0)
        )
        # Providers that bill input images on edits (WaveSpeed) charge per
        # reference forwarded, on top of the output images. Only billed when
        # the request produced images, like the output price itself.
        # A tier may set its own reference price (WaveSpeed's Krea 3 bills a
        # reference at the output's size).
        references = max(0, int(reference_count))
        per_reference = (
            tier.per_reference_image_price_usd
            if tier is not None and tier.per_reference_image_price_usd is not None
            else cfg.per_reference_image_price_usd
        )
        if images and references and per_reference is not None:
            image_usd += Decimal(references) * per_reference
        raw_usd += image_usd

        token_price_usd = get_price_feed().get_price()
        if token_price_usd <= 0:
            raise ValueError(f"Token price is non-positive: {token_price_usd}")

        scale = Decimal(10) ** _OPG_DECIMALS
        cost_smallest_units = max(
            0,
            int(
                ((raw_usd / token_price_usd) * scale).to_integral_value(
                    rounding=ROUND_CEILING
                )
            ),
        )
        # Reconcile USD from the rounded OPG integer so the two surfaced figures
        # are exactly consistent (clients verify: usd == opg / 10^decimals * price).
        settled_usd = (Decimal(cost_smallest_units) / scale) * token_price_usd

        logger.info(
            "DYNAMIC_SESSION_COST model=%s cost_source=%s input_tokens=%d "
            "output_tokens=%d cache_read_tokens=%d cache_write_tokens=%d "
            "images=%d image_usd=%s raw_usd=%s settled_usd=%s "
            "token_price_usd=%s decimals=%d cost=%d",
            model,
            cost_source,
            in_tok,
            out_tok,
            read_tok,
            write_tok,
            images,
            str(image_usd),
            str(raw_usd),
            str(settled_usd),
            str(token_price_usd),
            _OPG_DECIMALS,
            cost_smallest_units,
        )
        return SessionCost(
            cost_opg=cost_smallest_units,
            cost_usd=settled_usd,
            opg_price_usd=token_price_usd,
        )
    except Exception as exc:
        logger.critical(
            "Post-inference cost calculation failed (provider error) — "
            "client will NOT be charged: %s",
            exc,
            exc_info=True,
        )
        return None


def compute_web_search_cost() -> SessionCost | None:
    """Compute the flat cost of one /v1/web_search call.

    Same OPG conversion and ceiling-rounding as :func:`compute_session_cost`,
    with ``WEB_SEARCH_PRICE_USD`` as the raw USD amount — the endpoint has no
    token or model dimension. Returns ``None`` when the price feed is down
    (matching the token path: the request goes unsettled and the client is not
    charged, logged CRITICAL for reconciliation).
    """
    from tee_gateway.price_feed import get_price_feed

    try:
        token_price_usd = get_price_feed().get_price()
        if token_price_usd <= 0:
            raise ValueError(f"Token price is non-positive: {token_price_usd}")

        scale = Decimal(10) ** _OPG_DECIMALS
        cost_smallest_units = max(
            0,
            int(
                ((WEB_SEARCH_PRICE_USD / token_price_usd) * scale).to_integral_value(
                    rounding=ROUND_CEILING
                )
            ),
        )
        settled_usd = (Decimal(cost_smallest_units) / scale) * token_price_usd
        logger.info(
            "WEB_SEARCH_COST raw_usd=%s settled_usd=%s token_price_usd=%s cost=%d",
            str(WEB_SEARCH_PRICE_USD),
            str(settled_usd),
            str(token_price_usd),
            cost_smallest_units,
        )
        return SessionCost(
            cost_opg=cost_smallest_units,
            cost_usd=settled_usd,
            opg_price_usd=token_price_usd,
        )
    except Exception as exc:
        logger.critical(
            "Web search cost calculation failed — client will NOT be charged: %s",
            exc,
            exc_info=True,
        )
        return None
