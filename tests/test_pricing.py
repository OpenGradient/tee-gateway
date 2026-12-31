"""
Unit tests for dynamic pricing / cost calculation across all supported models.

Tests verify that:
  - Every user-facing model name resolves to the correct ModelConfig
  - compute_session_cost produces the right amount in OPG token
    smallest-units for supported models
  - Edge cases (unknown model) are handled correctly
"""

import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from tee_gateway.model_registry import (
    _MODEL_LOOKUP,
    SupportedModel,
    get_model_config,
)
from tee_gateway.pricing import compute_session_cost


# All pricing tests assume OPG = $1.00 so USD cost == OPG token amount.
_OPG_PRICE_USD = Decimal("1")


def _calc_opg(model: str, input_tokens: int, output_tokens: int) -> int:
    """Call compute_session_cost with the test price feed and return the OPG
    integer.  Returns -1 when the function returns None so tests can assert on
    failure paths without raising."""
    usage = {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    fake_feed = SimpleNamespace(get_price=lambda: _OPG_PRICE_USD)
    with patch("tee_gateway.price_feed.get_price_feed", return_value=fake_feed):
        result = compute_session_cost(model, usage)
    return -1 if result is None else result.cost_opg


def _expected_cost_opg(model: str, input_tokens: int, output_tokens: int) -> int:
    """Compute expected cost in OPG smallest units (18 decimals, ROUND_CEILING)."""
    from decimal import ROUND_CEILING

    cfg = get_model_config(model)
    total_usd = (
        Decimal(input_tokens) * cfg.input_price_usd
        + Decimal(output_tokens) * cfg.output_price_usd
    )
    return int((total_usd * Decimal(10**18)).to_integral_value(rounding=ROUND_CEILING))


# ---------------------------------------------------------------------------
# Model registry tests
# ---------------------------------------------------------------------------


class TestModelRegistry(unittest.TestCase):
    """All user-facing model names must resolve without error."""

    def test_all_lookup_keys_resolve(self):
        """Every key in _MODEL_LOOKUP must resolve to a valid ModelConfig."""
        for name, enum_val in _MODEL_LOOKUP.items():
            with self.subTest(model=name):
                cfg = get_model_config(name)
                self.assertIsNotNone(cfg)
                self.assertIsNotNone(cfg.provider)
                self.assertIsNotNone(cfg.api_name)
                if cfg.image_generation:
                    # Endpoint-based image models (Grok, Seedream) bill a flat
                    # per-image price; their token prices are intentionally 0.
                    self.assertIsNotNone(cfg.per_image_price_usd)
                    self.assertGreater(cfg.per_image_price_usd, 0)
                else:
                    self.assertGreater(cfg.input_price_usd, 0)
                    self.assertGreater(cfg.output_price_usd, 0)

    # ── Anthropic Sonnet ────────────────────────────────────────────────────

    def test_claude_sonnet_4_5_resolves(self):
        cfg = get_model_config("claude-sonnet-4-5")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000003"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000015"))

    def test_claude_sonnet_4_6_resolves(self):
        cfg = get_model_config("claude-sonnet-4-6")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000003"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000015"))

    def test_claude_haiku_5_5_resolves(self):
        cfg = get_model_config("claude-haiku-5-5")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.api_name, "claude-haiku-5-5")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000001"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000005"))
        # Non-default temperature/top_p/top_k return HTTP 400
        self.assertFalse(cfg.supports_temperature)

    def test_gemini_nano_banana_2_1_resolves(self):
        cfg = get_model_config("gemini-nano-banana-2.1")
        self.assertEqual(cfg.provider, "google")
        self.assertEqual(cfg.api_name, "gemini-nano-banana-2.1")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000015"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000075"))
        self.assertTrue(cfg.image_output)
        self.assertEqual(cfg.image_output_price_usd, Decimal("0.00003"))

    def test_gemini_nano_banana_3_resolves(self):
        cfg = get_model_config("gemini-nano-banana-3")
        self.assertEqual(cfg.provider, "google")
        self.assertEqual(cfg.api_name, "gemini-nano-banana-3")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000015"))
        # Output is dual-rate: text/thinking at output_price_usd, images at
        # image_output_price_usd ($7.50 vs $30 per MTok).
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000075"))
        self.assertTrue(cfg.image_output)
        self.assertEqual(cfg.image_output_price_usd, Decimal("0.00003"))
        self.assertFalse(cfg.supports_temperature)

    def test_claude_sonnet_5_6_resolves(self):
        cfg = get_model_config("claude-sonnet-5-6")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.api_name, "claude-sonnet-5-6")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00001"))
        # 0.05x input to read the cache, 1.25x to write it
        self.assertEqual(cfg.cache_read_price_usd, Decimal("0.0000001"))
        self.assertEqual(cfg.cache_write_price_usd, Decimal("0.0000025"))
        # temperature/top_p/top_k return HTTP 400
        self.assertFalse(cfg.supports_temperature)
        self.assertEqual(cfg, get_model_config("claude-sonnet-5.6"))

    def test_claude_sonnet_5_5_resolves(self):
        cfg = get_model_config("claude-sonnet-5-5")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.api_name, "claude-sonnet-5-5")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00001"))
        # Non-default temperature/top_p/top_k return HTTP 400
        self.assertFalse(cfg.supports_temperature)
        self.assertEqual(cfg, get_model_config("claude-sonnet-5.5"))

    def test_claude_sonnet_5_resolves(self):
        cfg = get_model_config("claude-sonnet-5")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.api_name, "claude-sonnet-5")
        # $2/$10 is the standard price; the planned rise to $3/$15 was dropped
        self.assertEqual(cfg.input_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00001"))
        # Adaptive-thinking-only; rejects the `temperature` field (HTTP 400)
        self.assertFalse(cfg.supports_temperature)

    # ── Anthropic Haiku ─────────────────────────────────────────────────────

    def test_claude_haiku_4_5_resolves(self):
        cfg = get_model_config("claude-haiku-4-5")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000001"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000005"))

    # ── Anthropic Opus ──────────────────────────────────────────────────────

    def test_claude_opus_4_5_resolves(self):
        cfg = get_model_config("claude-opus-4-5")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000005"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000025"))

    def test_claude_opus_4_6_resolves(self):
        cfg = get_model_config("claude-opus-4-6")
        self.assertEqual(cfg.provider, "anthropic")

    def test_claude_opus_4_8_resolves(self):
        cfg = get_model_config("claude-opus-4-8")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000005"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000025"))
        # Opus 4.7+ rejects the `temperature` field (HTTP 400)
        self.assertFalse(cfg.supports_temperature)

    def test_claude_opus_5_resolves(self):
        cfg = get_model_config("claude-opus-5")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.api_name, "claude-opus-5")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000005"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000025"))
        # Adaptive-thinking-only; rejects the `temperature` field (HTTP 400)
        self.assertFalse(cfg.supports_temperature)

    def test_claude_opus_5_6_resolves(self):
        cfg = get_model_config("claude-opus-5-6")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.api_name, "claude-opus-5-6")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000004"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00002"))
        # 0.05x input to read the cache, 1.25x to write it
        self.assertEqual(cfg.cache_read_price_usd, Decimal("0.0000002"))
        self.assertEqual(cfg.cache_write_price_usd, Decimal("0.000005"))
        # temperature/top_p/top_k return HTTP 400
        self.assertFalse(cfg.supports_temperature)
        self.assertEqual(cfg, get_model_config("claude-opus-5.6"))

    def test_claude_opus_5_5_resolves(self):
        cfg = get_model_config("claude-opus-5-5")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.api_name, "claude-opus-5-5")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000004"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00002"))
        # Adaptive-thinking-only; rejects the `temperature` field (HTTP 400)
        self.assertFalse(cfg.supports_temperature)

    def test_claude_opus_5_5_dotted_alias_resolves(self):
        cfg = get_model_config("claude-opus-5.5")
        self.assertEqual(cfg, get_model_config("claude-opus-5-5"))

    def test_claude_fable_5_resolves(self):
        cfg = get_model_config("claude-fable-5")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.api_name, "claude-fable-5")
        self.assertEqual(cfg.input_price_usd, Decimal("0.00001"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00005"))
        # Adaptive-thinking-only; rejects the `temperature` field (HTTP 400)
        self.assertFalse(cfg.supports_temperature)

    def test_claude_fable_5_2_resolves(self):
        cfg = get_model_config("claude-fable-5-2")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.api_name, "claude-fable-5-2")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000008"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00004"))
        # Adaptive-thinking-only; docs say omit temperature/top_p/top_k
        self.assertFalse(cfg.supports_temperature)

    def test_claude_fable_5_2_dotted_alias_resolves(self):
        cfg = get_model_config("claude-fable-5.2")
        self.assertEqual(cfg, get_model_config("claude-fable-5-2"))

    def test_claude_fable_5_1_resolves(self):
        cfg = get_model_config("claude-fable-5-1")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.api_name, "claude-fable-5-1")
        self.assertEqual(cfg.input_price_usd, Decimal("0.00001"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00005"))
        # Adaptive-thinking-only; rejects the `temperature` field (HTTP 400)
        self.assertFalse(cfg.supports_temperature)

    def test_claude_fable_5_1_dotted_alias_resolves(self):
        cfg = get_model_config("claude-fable-5.1")
        self.assertEqual(cfg, get_model_config("claude-fable-5-1"))

    # ── OpenAI ──────────────────────────────────────────────────────────────

    def test_gpt_4_1_resolves(self):
        cfg = get_model_config("gpt-4.1")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000008"))

    def test_gpt_4_1_full_date_resolves(self):
        cfg = get_model_config("gpt-4.1-2025-04-14")
        self.assertEqual(cfg, get_model_config("gpt-4.1"))

    def test_o4_mini_resolves(self):
        cfg = get_model_config("o4-mini")
        self.assertEqual(cfg.provider, "openai")

    def test_gpt_5_resolves(self):
        cfg = get_model_config("gpt-5")
        self.assertEqual(cfg.provider, "openai")

    def test_gpt_5_mini_resolves(self):
        cfg = get_model_config("gpt-5-mini")
        self.assertEqual(cfg.provider, "openai")

    def test_gpt_5_2_resolves(self):
        cfg = get_model_config("gpt-5.2")
        self.assertEqual(cfg.provider, "openai")

    def test_gpt_4_1_mini_resolves(self):
        cfg = get_model_config("gpt-4.1-mini")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000004"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000016"))

    def test_gpt_4_1_mini_dated_resolves(self):
        cfg = get_model_config("gpt-4.1-mini-2025-04-14")
        self.assertEqual(cfg, get_model_config("gpt-4.1-mini"))

    def test_gpt_4_1_nano_resolves(self):
        cfg = get_model_config("gpt-4.1-nano")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000001"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000004"))

    def test_gpt_4_1_nano_dated_resolves(self):
        cfg = get_model_config("gpt-4.1-nano-2025-04-14")
        self.assertEqual(cfg, get_model_config("gpt-4.1-nano"))

    def test_o3_resolves(self):
        cfg = get_model_config("o3")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.force_temperature, 1.0)

    def test_o3_dated_resolves(self):
        cfg = get_model_config("o3-2025-04-16")
        self.assertEqual(cfg, get_model_config("o3"))

    def test_gpt_5_4_resolves(self):
        cfg = get_model_config("gpt-5.4")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000025"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000015"))

    def test_gpt_5_4_mini_resolves(self):
        cfg = get_model_config("gpt-5.4-mini")
        self.assertEqual(cfg.provider, "openai")

    def test_gpt_5_4_nano_resolves(self):
        cfg = get_model_config("gpt-5.4-nano")
        self.assertEqual(cfg.provider, "openai")

    def test_gpt_5_5_resolves(self):
        cfg = get_model_config("gpt-5.5")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000005"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00003"))

    def test_gpt_5_6_sol_resolves(self):
        cfg = get_model_config("gpt-5.6-sol")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.api_name, "gpt-5.6-sol")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000005"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00003"))

    def test_gpt_5_6_alias_resolves_to_sol(self):
        cfg = get_model_config("gpt-5.6")
        self.assertEqual(cfg, get_model_config("gpt-5.6-sol"))

    def test_gpt_5_6_terra_resolves(self):
        cfg = get_model_config("gpt-5.6-terra")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000025"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000015"))

    def test_gpt_5_6_luna_resolves(self):
        cfg = get_model_config("gpt-5.6-luna")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000001"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000006"))

    def test_gpt_6_astra_resolves(self):
        cfg = get_model_config("gpt-6-astra")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.api_name, "gpt-6-astra")
        self.assertEqual(cfg.input_price_usd, Decimal("0.00001"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00005"))
        self.assertTrue(cfg.responses_api_for_tools)

    def test_gpt_6_3_astra_resolves(self):
        cfg = get_model_config("gpt-6.3-astra")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.api_name, "gpt-6.3-astra")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000008"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00004"))
        self.assertTrue(cfg.responses_api_for_tools)
        self.assertFalse(cfg.supports_temperature)
        self.assertEqual(cfg, get_model_config("gpt-6-3-astra"))

    def test_gpt_6_2_astra_resolves(self):
        cfg = get_model_config("gpt-6.2-astra")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.api_name, "gpt-6.2-astra")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000008"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00004"))
        self.assertTrue(cfg.responses_api_for_tools)
        self.assertFalse(cfg.supports_temperature)
        self.assertEqual(cfg, get_model_config("gpt-6-2-astra"))

    def test_gpt_6_2_sol_resolves(self):
        cfg = get_model_config("gpt-6.2-sol")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.api_name, "gpt-6.2-sol")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00001"))
        self.assertTrue(cfg.responses_api_for_tools)
        self.assertFalse(cfg.supports_temperature)
        self.assertEqual(cfg, get_model_config("gpt-6-2-sol"))

    def test_gpt_6_sol_resolves(self):
        cfg = get_model_config("gpt-6-sol")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.api_name, "gpt-6-sol")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00001"))
        self.assertTrue(cfg.responses_api_for_tools)
        self.assertFalse(cfg.supports_temperature)

    def test_gpt_6_luna_resolves(self):
        cfg = get_model_config("gpt-6-luna")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.api_name, "gpt-6-luna")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000001"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000005"))
        self.assertTrue(cfg.responses_api_for_tools)
        self.assertFalse(cfg.supports_temperature)

    def test_gpt_image_2_6_flare_resolves(self):
        cfg = get_model_config("gpt-image-2.6-flare")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.api_name, "gpt-image-2.6-flare")
        self.assertTrue(cfg.image_generation)
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.05"))
        self.assertEqual(get_model_config("gpt-image-2.6"), cfg)

    def test_gpt_image_2_6_sunburst_resolves(self):
        cfg = get_model_config("gpt-image-2.6-sunburst")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.api_name, "gpt-image-2.6-sunburst")
        self.assertTrue(cfg.image_generation)
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.05"))

    def test_gpt_image_2_5_flare_resolves(self):
        cfg = get_model_config("gpt-image-2.5-flare")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.api_name, "gpt-image-2.5-flare")
        self.assertTrue(cfg.image_generation)
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.05"))

    def test_gpt_image_2_5_bare_alias_resolves_to_flare(self):
        self.assertEqual(
            get_model_config("gpt-image-2.5"),
            get_model_config("gpt-image-2.5-flare"),
        )

    def test_gpt_image_2_5_sunburst_resolves(self):
        cfg = get_model_config("gpt-image-2.5-sunburst")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.api_name, "gpt-image-2.5-sunburst")
        self.assertTrue(cfg.image_generation)
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.05"))

    # ── Google ──────────────────────────────────────────────────────────────

    def test_gemini_2_5_flash_resolves(self):
        cfg = get_model_config("gemini-2.5-flash")
        self.assertEqual(cfg.provider, "google")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000003"))

    def test_gemini_2_5_pro_resolves(self):
        cfg = get_model_config("gemini-2.5-pro")
        self.assertEqual(cfg.provider, "google")

    def test_gemini_2_5_flash_lite_resolves(self):
        cfg = get_model_config("gemini-2.5-flash-lite")
        self.assertEqual(cfg.provider, "google")

    def test_gemini_3_flash_preview_resolves(self):
        cfg = get_model_config("gemini-3-flash-preview")
        self.assertEqual(cfg.provider, "google")

    def test_gemini_3_1_pro_preview_resolves(self):
        cfg = get_model_config("gemini-3.1-pro-preview")
        self.assertEqual(cfg.provider, "google")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000012"))
        self.assertEqual(cfg.thinking_budget, 128)

    def test_gemini_3_5_flash_resolves(self):
        cfg = get_model_config("gemini-3.5-flash")
        self.assertEqual(cfg.provider, "google")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000015"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000009"))

    def test_gemini_3_5_flash_lite_resolves(self):
        cfg = get_model_config("gemini-3.5-flash-lite")
        self.assertEqual(cfg.provider, "google")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000003"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000025"))

    def test_gemini_3_6_flash_resolves(self):
        cfg = get_model_config("gemini-3.6-flash")
        self.assertEqual(cfg.provider, "google")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000015"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000075"))

    def test_gemini_3_7_flash_resolves(self):
        cfg = get_model_config("gemini-3.7-flash")
        self.assertEqual(cfg.provider, "google")
        self.assertEqual(cfg.api_name, "gemini-3.7-flash")
        self.assertEqual(cfg.input_price_usd, Decimal("0.00000075"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00000375"))

    def test_gemini_3_8_flash_resolves(self):
        cfg = get_model_config("gemini-3.8-flash")
        self.assertEqual(cfg.provider, "google")
        self.assertEqual(cfg.api_name, "gemini-3.8-flash")
        self.assertEqual(cfg.input_price_usd, Decimal("0.00000075"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00000375"))

    def test_gemini_4_neon_resolves(self):
        for name in ("gemini-4-neon", "gemini-4.0-neon"):
            cfg = get_model_config(name)
            self.assertEqual(cfg.provider, "google")
            self.assertEqual(cfg.api_name, "gemini-4-neon")
            self.assertEqual(cfg.input_price_usd, Decimal("0.000003"))
            self.assertEqual(cfg.output_price_usd, Decimal("0.000015"))
            self.assertFalse(cfg.supports_temperature)

    def test_gemini_helium_resolves(self):
        for name in ("gemini-helium", "gemini-helium-latest", "google/gemini-helium"):
            cfg = get_model_config(name)
            self.assertEqual(cfg.provider, "google")
            self.assertEqual(cfg.api_name, "gemini-helium")
            self.assertEqual(cfg.input_price_usd, Decimal("0.0000015"))
            self.assertEqual(cfg.output_price_usd, Decimal("0.0000075"))
            self.assertFalse(cfg.supports_temperature)

    def test_gemini_4_hydrogen_resolves(self):
        for name in ("gemini-4-hydrogen", "gemini-4.0-hydrogen"):
            cfg = get_model_config(name)
            self.assertEqual(cfg.provider, "google")
            self.assertEqual(cfg.api_name, "gemini-4-hydrogen")
            self.assertEqual(cfg.input_price_usd, Decimal("0.0000015"))
            self.assertEqual(cfg.output_price_usd, Decimal("0.0000075"))
            self.assertFalse(cfg.supports_temperature)

    def test_gemini_4_carbon_resolves(self):
        for name in ("gemini-4-carbon", "gemini-4.0-carbon"):
            cfg = get_model_config(name)
            self.assertEqual(cfg.provider, "google")
            self.assertEqual(cfg.api_name, "gemini-4-carbon")
            self.assertEqual(cfg.input_price_usd, Decimal("0.000004"))
            self.assertEqual(cfg.output_price_usd, Decimal("0.00002"))
            self.assertFalse(cfg.supports_temperature)

    def test_gemini_4_argon_resolves(self):
        cfg = get_model_config("gemini-4-argon")
        self.assertEqual(cfg.provider, "google")
        self.assertEqual(cfg.api_name, "gemini-4-argon")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000004"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00002"))
        self.assertFalse(cfg.supports_temperature)

    def test_gemini_3_1_flash_image_resolves(self):
        cfg = get_model_config("gemini-3.1-flash-image")
        self.assertEqual(cfg.provider, "google")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000005"))
        # Output is dual-rate: text/thinking at output_price_usd, images at
        # image_output_price_usd ($3 vs $60 per MTok).
        self.assertEqual(cfg.output_price_usd, Decimal("0.000003"))
        self.assertEqual(cfg.image_output_price_usd, Decimal("0.00006"))
        self.assertTrue(cfg.image_output)

    # ── xAI Grok ────────────────────────────────────────────────────────────

    def test_grok_4_7_resolves(self):
        cfg = get_model_config("grok-4.7")
        self.assertEqual(cfg.provider, "x-ai")
        self.assertEqual(cfg.api_name, "grok-4.7")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000006"))

    def test_grok_4_6_resolves(self):
        cfg = get_model_config("grok-4.6")
        self.assertEqual(cfg.provider, "x-ai")
        self.assertEqual(cfg.api_name, "grok-4.6")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000006"))

    def test_grok_4_5_resolves(self):
        cfg = get_model_config("grok-4.5")
        self.assertEqual(cfg.provider, "x-ai")
        self.assertEqual(cfg.api_name, "grok-4.5")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000006"))

    def test_grok_4_5_latest_resolves(self):
        cfg = get_model_config("grok-4.5-latest")
        self.assertEqual(cfg, get_model_config("grok-4.5"))

    def test_grok_4_resolves(self):
        cfg = get_model_config("grok-4")
        self.assertEqual(cfg.provider, "x-ai")

    def test_grok_4_fast_resolves(self):
        cfg = get_model_config("grok-4-fast")
        self.assertEqual(cfg.provider, "x-ai")

    def test_grok_4_1_fast_resolves(self):
        cfg = get_model_config("grok-4-1-fast")
        self.assertEqual(cfg.provider, "x-ai")

    def test_grok_4_1_fast_dot_notation_resolves(self):
        cfg = get_model_config("grok-4.1-fast")
        self.assertEqual(cfg, get_model_config("grok-4-1-fast"))

    def test_grok_3_mini_resolves(self):
        cfg = get_model_config("grok-3-mini")
        self.assertEqual(cfg.provider, "x-ai")

    def test_grok_3_resolves(self):
        cfg = get_model_config("grok-3")
        self.assertEqual(cfg.provider, "x-ai")

    def test_grok_4_20_reasoning_resolves(self):
        cfg = get_model_config("grok-4.20-reasoning")
        self.assertEqual(cfg.provider, "x-ai")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000006"))

    def test_grok_4_20_non_reasoning_resolves(self):
        cfg = get_model_config("grok-4.20-non-reasoning")
        self.assertEqual(cfg.provider, "x-ai")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000006"))

    def test_grok_code_fast_1_resolves(self):
        cfg = get_model_config("grok-code-fast-1")
        self.assertEqual(cfg.provider, "x-ai")
        # Retired 2026-05-15 and redirected to grok-build-0.1; xAI bills it at
        # grok-4.3's rate, so that is what we charge.
        self.assertEqual(cfg.input_price_usd, Decimal("0.00000125"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000025"))

    def test_retired_xai_slugs_priced_at_grok_4_3_rate(self):
        """Every slug xAI retired on 2026-05-15 bills at grok-4.3's rate.

        xAI redirects each of these to a live model and bills the request at
        grok-4.3's price whatever name was sent, so pricing them at their old
        pre-retirement rates made the gateway eat the difference (grok-4-fast
        was 6.25x under on input, 5x on output).
        """
        live = get_model_config("grok-4.3")
        for name in (
            "grok-4",
            "grok-4-fast",
            "grok-4-1-fast",
            "grok-4-1-fast-non-reasoning",
            "grok-code-fast-1",
            "grok-3",
            "grok-3-mini",
        ):
            with self.subTest(model=name):
                cfg = get_model_config(name)
                self.assertEqual(cfg.input_price_usd, live.input_price_usd)
                self.assertEqual(cfg.output_price_usd, live.output_price_usd)

    def test_grok_imagine_image_2_0_resolves(self):
        cfg = get_model_config("grok-imagine-image-2.0")
        self.assertEqual(cfg.provider, "x-ai")
        self.assertEqual(cfg.api_name, "grok-imagine-image-2.0")
        self.assertTrue(cfg.image_generation)
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.04"))

    def test_grok_imagine_image_2_0_dash_alias_resolves(self):
        self.assertEqual(
            get_model_config("grok-imagine-image-2-0"),
            get_model_config("grok-imagine-image-2.0"),
        )

    def test_claude_opus_4_7_resolves(self):
        cfg = get_model_config("claude-opus-4-7")
        self.assertEqual(cfg.provider, "anthropic")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000005"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000025"))

    # ── ByteDance (BytePlus ModelArk) ───────────────────────────────────────

    def test_seed_1_6_resolves(self):
        cfg = get_model_config("seed-1.6")
        self.assertEqual(cfg.provider, "bytedance")
        self.assertEqual(cfg.api_name, "seed-1-6-250615")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000008"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000008"))

    def test_seed_1_6_dated_alias_resolves(self):
        cfg = get_model_config("seed-1-6-250615")
        self.assertEqual(cfg, get_model_config("seed-1.6"))

    def test_seed_1_8_resolves(self):
        cfg = get_model_config("seed-1.8")
        self.assertEqual(cfg.provider, "bytedance")
        self.assertEqual(cfg.api_name, "seed-1-8-251228")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000008"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000008"))

    def test_seed_1_8_dated_alias_resolves(self):
        cfg = get_model_config("seed-1-8-251228")
        self.assertEqual(cfg, get_model_config("seed-1.8"))

    def test_seed_2_0_lite_resolves(self):
        cfg = get_model_config("seed-2.0-lite")
        self.assertEqual(cfg.provider, "bytedance")
        self.assertEqual(cfg.api_name, "seed-2-0-lite-260228")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000004"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000016"))

    def test_seed_2_0_lite_dated_alias_resolves(self):
        cfg = get_model_config("seed-2-0-lite-260228")
        self.assertEqual(cfg, get_model_config("seed-2.0-lite"))

    def test_dola_seed_2_0_mini_resolves(self):
        cfg = get_model_config("dola-seed-2.0-mini")
        self.assertEqual(cfg.provider, "bytedance")
        self.assertEqual(cfg.api_name, "ep-20260624214211-j4vhk")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000001"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000004"))

    def test_dola_seed_2_0_mini_aliases_resolve(self):
        self.assertEqual(
            get_model_config("dola-seed-2-0-mini"),
            get_model_config("dola-seed-2.0-mini"),
        )

    def test_deepseek_v4_flash_resolves(self):
        cfg = get_model_config("deepseek-v4-flash")
        self.assertEqual(cfg.provider, "bytedance")
        self.assertEqual(cfg.api_name, "deepseek-v4-flash-260425")
        self.assertEqual(cfg.input_price_usd, Decimal("0.00000014"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00000028"))

    def test_deepseek_v4_flash_dated_alias_resolves(self):
        cfg = get_model_config("deepseek-v4-flash-260425")
        self.assertEqual(cfg, get_model_config("deepseek-v4-flash"))

    def test_deepseek_v4_pro_resolves(self):
        cfg = get_model_config("deepseek-v4-pro")
        self.assertEqual(cfg.provider, "openrouter")
        self.assertEqual(cfg.api_name, "deepseek/deepseek-v4-pro-0813")
        self.assertEqual(cfg.openrouter_provider, "relace")
        self.assertEqual(cfg.input_price_usd, Decimal("0.00000055"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000002"))
        self.assertEqual(cfg.cache_read_price_usd, Decimal("0.0000003"))

    def test_deepseek_v4_pro_aliases_resolve(self):
        for alias in (
            "deepseek-v4-pro-0813",
            "deepseek/deepseek-v4-pro-0813",
            "deepseek-v4-pro-260425",
        ):
            with self.subTest(alias=alias):
                self.assertEqual(
                    get_model_config(alias), get_model_config("deepseek-v4-pro")
                )

    def test_seedream_5_0_lite_resolves(self):
        cfg = get_model_config("seedream-5.0-lite")
        self.assertEqual(cfg.provider, "bytedance")
        self.assertEqual(cfg.api_name, "ep-20260624213657-7zc5n")
        self.assertTrue(cfg.image_generation)
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.035"))

    def test_seedream_5_0_lite_aliases_resolve(self):
        self.assertEqual(
            get_model_config("seedream-5-0-lite"),
            get_model_config("seedream-5.0-lite"),
        )

    def test_seedream_5_5_resolves(self):
        cfg = get_model_config("seedream-5.5")
        self.assertEqual(cfg.provider, "bytedance")
        self.assertEqual(cfg.api_name, "ep-20261209011115-zkd28")
        self.assertTrue(cfg.image_generation)
        # ModelArk prices Seedream 5.5 by pixel count: $0.020 up to 2.6 MP
        # (the "1.5K" tier, the default), $0.035 up to 4.6 MP ("2K"), and
        # $0.008 per input image.
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.02"))
        self.assertEqual(cfg.per_reference_image_price_usd, Decimal("0.008"))
        self.assertEqual(cfg.image_default_resolution, "1.5K")
        self.assertEqual(
            {k: t.per_image_price_usd for k, t in cfg.image_resolutions.items()},
            {"1.5K": Decimal("0.02"), "2K": Decimal("0.035")},
        )
        # The API rejects both fields outright.
        self.assertNotIn("sequential_image_generation", cfg.image_extra_params)
        self.assertNotIn("stream", cfg.image_extra_params)

    def test_seedream_5_5_aliases_resolve(self):
        for alias in (
            "seedream-5-5",
            "dola-seedream-5-5-261028",
            "ep-20261209011115-zkd28",
        ):
            with self.subTest(alias=alias):
                self.assertEqual(
                    get_model_config(alias), get_model_config("seedream-5.5")
                )

    def test_seedream_5_5_sizes_stay_within_their_billed_tier(self):
        # ModelArk's price lines: 1536^2 x 1.05^2 and 2048^2 x 1.05^2 pixels.
        lines = {"1.5K": (921_600, 2_601_123), "2K": (2_601_124, 4_624_220)}
        cfg = get_model_config("seedream-5.5")
        for tier_name, (low, high) in lines.items():
            for ratio, size in cfg.image_resolutions[tier_name].aspect_ratios.items():
                with self.subTest(tier=tier_name, ratio=ratio):
                    w, h = (int(v) for v in size.split("x"))
                    self.assertGreaterEqual(w * h, low)
                    self.assertLessEqual(w * h, high)

    def test_seedance_5_0_resolves(self):
        cfg = get_model_config("seedance-5.0")
        self.assertEqual(cfg.provider, "bytedance")
        self.assertEqual(cfg.api_name, "ep-20260803211347-hq9k8")
        self.assertTrue(cfg.image_generation)
        # ModelArk prices Seedream 5.0 pro by pixel count: $0.045 up to 2.61 MP
        # (the "1.5K" tier, the default), $0.09 above (the "2K" tier).
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.045"))
        self.assertEqual(cfg.image_default_resolution, "1.5K")
        self.assertEqual(
            {k: t.per_image_price_usd for k, t in cfg.image_resolutions.items()},
            {"1.5K": Decimal("0.045"), "2K": Decimal("0.09")},
        )

    def test_seedance_5_0_aliases_resolve(self):
        self.assertEqual(
            get_model_config("seedance-5-0"),
            get_model_config("seedance-5.0"),
        )
        self.assertEqual(
            get_model_config("ep-20260803211347-hq9k8"),
            get_model_config("seedance-5.0"),
        )

    # ── Nous Research models (OpenRouter) ───────────────────────────────────

    def test_hermes_4_405b_resolves(self):
        cfg = get_model_config("hermes-4-405b")
        self.assertEqual(cfg.provider, "openrouter")
        self.assertEqual(cfg.api_name, "nousresearch/hermes-4-405b")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000001"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000003"))

    def test_hermes_4_70b_is_gone(self):
        """OpenRouter delisted nousresearch/hermes-4-70b.

        It is absent from openrouter.ai/api/v1/models, so every request
        returned "404 No endpoints found". Rejecting it here beats forwarding
        a request that cannot succeed.
        """
        for name in ("hermes-4-70b", "nousresearch/hermes-4-70b"):
            with self.subTest(model=name):
                with self.assertRaises(ValueError):
                    get_model_config(name)

    def test_openrouter_canonical_hermes_aliases_resolve(self):
        self.assertEqual(
            get_model_config("nousresearch/hermes-4-405b"),
            get_model_config("hermes-4-405b"),
        )

    def test_kimi_k3_2_flash_resolves(self):
        cfg = get_model_config("kimi-k3.2-flash")
        self.assertEqual(cfg.provider, "openrouter")
        self.assertEqual(cfg.api_name, "moonshotai/kimi-k3.2-flash")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000003"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000012"))
        self.assertEqual(cfg.cache_read_price_usd, Decimal("0.000000006"))
        self.assertFalse(cfg.supports_temperature)
        for alias in ("kimi-k3-2-flash", "moonshotai/kimi-k3.2-flash"):
            with self.subTest(alias=alias):
                self.assertEqual(get_model_config(alias), cfg)

    def test_hy4_1_flash_resolves(self):
        cfg = get_model_config("hy4.1-flash")
        self.assertEqual(cfg.provider, "openrouter")
        self.assertEqual(cfg.api_name, "tencent/hy4.1-flash")
        self.assertEqual(cfg.input_price_usd, Decimal("0.00000007"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000000281"))
        self.assertEqual(cfg.cache_read_price_usd, Decimal("0.000000003"))
        self.assertTrue(cfg.supports_temperature)
        for alias in ("hy4-1-flash", "tencent/hy4.1-flash"):
            with self.subTest(alias=alias):
                self.assertEqual(get_model_config(alias), cfg)

    def test_hy4_flash_resolves(self):
        cfg = get_model_config("hy4-flash")
        self.assertEqual(cfg.provider, "openrouter")
        self.assertEqual(cfg.api_name, "tencent/hy4-flash")
        self.assertEqual(cfg.input_price_usd, Decimal("0.00000007"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000000281"))
        self.assertEqual(cfg.cache_read_price_usd, Decimal("0.000000003"))
        self.assertEqual(cfg, get_model_config("tencent/hy4-flash"))

    def test_hy3_names_resolve_to_hy4_flash(self):
        # OpenRouter no longer serves Hy3 (404 "no provider serves this model
        # anymore"); its names route to Hy4 Flash so older clients keep working.
        for alias in ("hy3", "tencent/hy3", "tencent/hy3:floor"):
            with self.subTest(alias=alias):
                self.assertEqual(get_model_config(alias), get_model_config("hy4-flash"))

    def test_kimi_k3_1_pro_abliterated_resolves(self):
        cfg = get_model_config("kimi-k3.1-pro-abliterated")
        self.assertEqual(cfg.provider, "refuseless")
        self.assertEqual(cfg.api_name, "kimi-k3.1-pro-abliterated")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000015"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000003"))
        self.assertFalse(cfg.supports_temperature)
        self.assertEqual(cfg, get_model_config("kimi-k3-1-pro-abliterated"))
        self.assertEqual(cfg, get_model_config("moonshotai/kimi-k3.1-pro-abliterated"))

    def test_glm_5_4_abliterated_resolves(self):
        cfg = get_model_config("glm-5.4-abliterated")
        self.assertEqual(cfg.provider, "refuseless")
        self.assertEqual(cfg.api_name, "glm-5.4-abliterated")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000012"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000022"))
        self.assertFalse(cfg.supports_temperature)
        self.assertEqual(cfg, get_model_config("glm-5-4-abliterated"))

    def test_qwen4_35b_abliterated_resolves(self):
        cfg = get_model_config("qwen4-35b-abliterated")
        self.assertEqual(cfg.provider, "refuseless")
        self.assertEqual(cfg.api_name, "qwen4-35b-abliterated")
        self.assertEqual(cfg.input_price_usd, Decimal("0.00000005"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00000016"))
        self.assertTrue(cfg.supports_temperature)
        self.assertEqual(cfg, get_model_config("qwen-4-35b-abliterated"))

    def test_deepseek_v4_1_flash_abliterated_fast_resolves(self):
        cfg = get_model_config("deepseek-v4.1-flash-abliterated-fast")
        self.assertEqual(cfg.provider, "refuseless")
        self.assertEqual(cfg.api_name, "deepseek-v4.1-flash-abliterated-fast")
        self.assertEqual(cfg.input_price_usd, Decimal("0.00000012"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.00000045"))
        self.assertTrue(cfg.supports_temperature)
        self.assertEqual(cfg, get_model_config("deepseek-v4-1-flash-abliterated-fast"))
        self.assertNotEqual(cfg, get_model_config("deepseek-v4.1-flash-abliterated"))

    def test_stock_kimi_k3_1_pro_names_resolve_to_abliterated(self):
        # The abliterated model replaced Moonshot's stock K3.1 Pro, so clients
        # still sending the stock names are served (and billed) by Refuseless.
        cfg = get_model_config("kimi-k3.1-pro-abliterated")
        for name in (
            "kimi-k3.1-pro",
            "kimi-k3-1-pro",
            "kimi-3.1-pro",
            "moonshotai/kimi-k3.1-pro",
        ):
            with self.subTest(name=name):
                self.assertEqual(get_model_config(name), cfg)

    def test_deepseek_v4_1_flash_1214_abliterated_resolves(self):
        cfg = get_model_config("deepseek-v4.1-flash-1214-abliterated")
        self.assertEqual(cfg.provider, "nearai")
        self.assertEqual(
            cfg.api_name, "deepseek-ai/DeepSeek-V4.1-Flash-1214-abliterated"
        )
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000003"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000012"))
        self.assertFalse(cfg.supports_temperature)
        self.assertEqual(cfg, get_model_config("deepseek-v4-1-flash-1214-abliterated"))
        self.assertEqual(
            cfg, get_model_config("deepseek-ai/DeepSeek-V4.1-Flash-1214-abliterated")
        )
        # The unversioned alias stays pinned to the 1017 checkpoint.
        self.assertNotEqual(cfg, get_model_config("deepseek-v4.1-flash-abliterated"))

    def test_deepseek_v4_1_flash_abliterated_resolves(self):
        cfg = get_model_config("deepseek-v4.1-flash-abliterated")
        self.assertEqual(cfg.provider, "nearai")
        self.assertEqual(
            cfg.api_name, "deepseek-ai/DeepSeek-V4.1-Flash-1017-abliterated"
        )
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000003"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000012"))
        self.assertTrue(cfg.supports_temperature)
        self.assertEqual(cfg, get_model_config("deepseek-v4-1-flash-abliterated"))
        self.assertEqual(cfg, get_model_config("deepseek-v4.1-flash-1017-abliterated"))
        self.assertEqual(
            cfg, get_model_config("deepseek-ai/DeepSeek-V4.1-Flash-1017-abliterated")
        )

    def test_deepseek_v4_1_flash_abliterated_refuseless_resolves(self):
        cfg = get_model_config("deepseek-v4.1-flash-abliterated-refuseless")
        self.assertEqual(cfg.provider, "refuseless")
        self.assertEqual(cfg.api_name, "deepseek-v4.1-flash-abliterated")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000003"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000012"))
        self.assertTrue(cfg.supports_temperature)
        self.assertEqual(
            cfg, get_model_config("deepseek-v4-1-flash-abliterated-refuseless")
        )

    def test_aion_3_5_resolves(self):
        cfg = get_model_config("aion-3.5")
        self.assertEqual(cfg.provider, "openrouter")
        self.assertEqual(cfg.api_name, "aion-labs/aion-3.5")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000003"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000006"))
        self.assertIsNone(cfg.openrouter_provider)
        self.assertEqual(cfg, get_model_config("aion-3-5"))
        self.assertEqual(cfg, get_model_config("aion-labs/aion-3.5"))

    def test_ergo_1_0_resolves(self):
        cfg = get_model_config("ergo-1.0")
        self.assertEqual(cfg.provider, "openrouter")
        self.assertEqual(cfg.api_name, "amazon/ergo-1.0")
        self.assertEqual(cfg.openrouter_provider, "amazon-bedrock/global")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000001"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000003"))
        self.assertFalse(cfg.supports_temperature)
        for alias in ("ergo-1-0", "ergo", "amazon/ergo-1.0"):
            with self.subTest(alias=alias):
                self.assertEqual(cfg, get_model_config(alias))

    def test_hy4_resolves(self):
        cfg = get_model_config("hy4")
        self.assertEqual(cfg.provider, "openrouter")
        self.assertEqual(cfg.api_name, "tencent/hy4")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000000834"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000002501"))
        self.assertEqual(cfg.cache_read_price_usd, Decimal("0.000000042"))
        # Hy4 Preview has no OpenRouter endpoints left; its names route to Hy4.
        for alias in ("tencent/hy4", "hy4-preview", "tencent/hy4-preview"):
            with self.subTest(alias=alias):
                self.assertEqual(cfg, get_model_config(alias))

    # ── Z.ai (Model API) ───────────────────────────────────────────────────

    def test_glm_5_2_resolves(self):
        # GLM-5.2 is served via a BytePlus ModelArk deployment endpoint, not
        # Z.ai's own API; pricing is unchanged.
        cfg = get_model_config("glm-5.2")
        self.assertEqual(cfg.provider, "bytedance")
        self.assertEqual(cfg.api_name, "ep-20260803211658-fwpzs")
        self.assertEqual(cfg.input_price_usd, Decimal("0.0000014"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.0000044"))

    def test_glm_5_2_ep_alias_resolves(self):
        self.assertEqual(
            get_model_config("ep-20260803211658-fwpzs"),
            get_model_config("glm-5.2"),
        )

    def test_glm_image_resolves(self):
        cfg = get_model_config("glm-image")
        self.assertEqual(cfg.provider, "zai")
        self.assertEqual(cfg.api_name, "glm-image")
        self.assertTrue(cfg.image_generation)
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.015"))

    # ── abliteration.ai ──────────────────────────────────────────────────────

    def test_abliterated_large_v2_resolves(self):
        cfg = get_model_config("abliterated-model-large-v2")
        self.assertEqual(cfg.provider, "abliteration")
        self.assertEqual(cfg.api_name, "abliterated-model-large-v2")
        self.assertEqual(cfg.input_price_usd, Decimal("0.000003"))
        self.assertEqual(cfg.output_price_usd, Decimal("0.000005"))

    def test_abliterated_large_v2_aliases_resolve(self):
        for alias in (
            "abliterated-large-v2",
            "abliteration/abliterated-model-large-v2",
        ):
            self.assertEqual(
                get_model_config(alias),
                get_model_config("abliterated-model-large-v2"),
            )

    # ── WaveSpeed ────────────────────────────────────────────────────────────

    def test_qwen_image_3_0_pro_resolves(self):
        cfg = get_model_config("qwen-image-3.0-pro")
        self.assertEqual(cfg.provider, "wavespeed")
        self.assertEqual(cfg.api_name, "alibaba/qwen-image-3.0-pro/text-to-image")
        self.assertEqual(cfg.image_edit_model, "alibaba/qwen-image-3.0-pro/edit")
        self.assertTrue(cfg.image_generation)
        # WaveSpeed's model pages: $0.04 per 1k image, $0.075 per 2k image,
        # $0.003 per input image on edits (1-3 of them).
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.04"))
        self.assertEqual(cfg.image_default_resolution, "1K")
        self.assertEqual(
            {k: t.per_image_price_usd for k, t in cfg.image_resolutions.items()},
            {"1K": Decimal("0.04"), "2K": Decimal("0.075")},
        )
        self.assertEqual(cfg.per_reference_image_price_usd, Decimal("0.003"))
        self.assertEqual(cfg.image_max_references, 3)

    def test_qwen_image_3_0_pro_aliases_resolve(self):
        for alias in (
            "qwen-image-3-0-pro",
            "qwen-image-3-pro",
            "alibaba/qwen-image-3.0-pro",
            "alibaba/qwen-image-3.0-pro/text-to-image",
            "Qwen-Image-3.0-Pro",
        ):
            with self.subTest(alias=alias):
                self.assertEqual(
                    get_model_config(alias), get_model_config("qwen-image-3.0-pro")
                )

    def test_qwen_image_3_5_resolves(self):
        cfg = get_model_config("qwen-image-3.5")
        self.assertEqual(cfg.provider, "wavespeed")
        self.assertEqual(cfg.api_name, "alibaba/qwen-image-3.5/text-to-image")
        self.assertEqual(cfg.image_edit_model, "alibaba/qwen-image-3.5/edit")
        self.assertTrue(cfg.image_generation)
        # WaveSpeed's model pages: $0.012 per 1k image, $0.024 per 2k image,
        # $0.008 per input image on edits (1-10 of them).
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.012"))
        self.assertEqual(cfg.image_default_resolution, "1K")
        self.assertEqual(
            {
                k: (t.per_image_price_usd, dict(t.extra_params))
                for k, t in cfg.image_resolutions.items()
            },
            {
                "1K": (Decimal("0.012"), {"resolution": "1k"}),
                "2K": (Decimal("0.024"), {"resolution": "2k"}),
            },
        )
        self.assertEqual(cfg.per_reference_image_price_usd, Decimal("0.008"))
        self.assertEqual(cfg.image_max_references, 10)
        self.assertEqual(
            dict(cfg.image_extra_params), {"enable_prompt_expansion": False}
        )

    def test_qwen_image_3_5_aliases_resolve(self):
        for alias in (
            "qwen-image-3-5",
            "alibaba/qwen-image-3.5",
            "alibaba/qwen-image-3.5/text-to-image",
            "Qwen-Image-3.5",
        ):
            with self.subTest(alias=alias):
                self.assertEqual(
                    get_model_config(alias), get_model_config("qwen-image-3.5")
                )

    def test_muse_image_2_resolves(self):
        cfg = get_model_config("muse-image-2")
        self.assertEqual(cfg.provider, "wavespeed")
        self.assertEqual(cfg.api_name, "meta/muse-image-2/text-to-image")
        self.assertEqual(cfg.image_edit_model, "meta/muse-image-2/edit")
        self.assertTrue(cfg.image_generation)
        # WaveSpeed's model pages: a flat $0.011 per image at 1k or 2k,
        # input images not billed.
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.011"))
        self.assertFalse(cfg.per_reference_image_price_usd)
        self.assertEqual(cfg.image_default_resolution, "2K")
        self.assertEqual(
            {
                k: (t.per_image_price_usd, dict(t.extra_params))
                for k, t in cfg.image_resolutions.items()
            },
            {
                "1K": (Decimal("0.011"), {"resolution": "1k"}),
                "2K": (Decimal("0.011"), {"resolution": "2k"}),
            },
        )
        self.assertEqual(dict(cfg.image_extra_params), {"output_format": "png"})
        self.assertEqual(cfg.image_max_references, 10)
        self.assertEqual(len(cfg.image_aspect_ratios), 11)

    def test_muse_image_2_aliases_resolve(self):
        for alias in (
            "muse-image-2.0",
            "muse-image-2-0",
            "meta/muse-image-2",
            "meta/muse-image-2/text-to-image",
            "Muse-Image-2",
        ):
            with self.subTest(alias=alias):
                self.assertEqual(
                    get_model_config(alias), get_model_config("muse-image-2")
                )

    def test_minimax_h3_image_resolves(self):
        cfg = get_model_config("minimax-h3-image")
        self.assertEqual(cfg.provider, "wavespeed")
        self.assertEqual(cfg.api_name, "minimax/h3-image/text-to-image")
        self.assertEqual(cfg.image_edit_model, "minimax/h3-image/edit")
        self.assertTrue(cfg.image_generation)
        # WaveSpeed's model pages: $0.03 per image at 1k/2k, $0.09 at 4k,
        # $0.008 per input image on edits at any tier.
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.03"))
        self.assertEqual(cfg.per_reference_image_price_usd, Decimal("0.008"))
        self.assertEqual(cfg.image_default_resolution, "2K")
        self.assertEqual(
            {
                k: (t.per_image_price_usd, dict(t.extra_params))
                for k, t in cfg.image_resolutions.items()
            },
            {
                "1K": (Decimal("0.03"), {"resolution": "1k"}),
                "2K": (Decimal("0.03"), {"resolution": "2k"}),
                "4K": (Decimal("0.09"), {"resolution": "4k"}),
            },
        )
        self.assertEqual(dict(cfg.image_extra_params), {"output_format": "png"})
        self.assertEqual(cfg.image_max_references, 10)

    def test_minimax_h3_image_aliases_resolve(self):
        for alias in (
            "minimax-h3",
            "minimax/minimax-h3-image",
            "minimax/h3-image",
            "minimax/h3-image/text-to-image",
            "MiniMax-H3-Image",
        ):
            with self.subTest(alias=alias):
                self.assertEqual(
                    get_model_config(alias), get_model_config("minimax-h3-image")
                )

    def test_krea_3_resolves(self):
        cfg = get_model_config("krea-3")
        self.assertEqual(cfg.provider, "wavespeed")
        self.assertEqual(cfg.api_name, "krea/v3/text-to-image")
        self.assertEqual(cfg.image_edit_model, "krea/v3/edit")
        self.assertTrue(cfg.image_generation)
        # Quality variant at medium reasoning on every request; neither is billed.
        self.assertEqual(
            dict(cfg.image_extra_params),
            {"model": "berry", "reasoning_level": "medium"},
        )
        # WaveSpeed's formula: $0.03 x output MP x (1 + references).
        self.assertEqual(cfg.per_image_price_usd, Decimal("0.03"))
        self.assertEqual(cfg.per_reference_image_price_usd, Decimal("0.03"))
        self.assertEqual(cfg.image_default_resolution, "1K")
        self.assertEqual(
            {
                k: (t.per_image_price_usd, t.per_reference_image_price_usd)
                for k, t in cfg.image_resolutions.items()
            },
            {
                "1K": (Decimal("0.03"), Decimal("0.03")),
                "2K": (Decimal("0.12"), Decimal("0.12")),
            },
        )
        self.assertEqual(cfg.image_max_references, 8)

    def test_krea_3_aliases_resolve(self):
        for alias in (
            "krea-v3",
            "krea3",
            "krea/v3",
            "krea/v3/text-to-image",
            "Krea-3",
        ):
            with self.subTest(alias=alias):
                self.assertEqual(get_model_config(alias), get_model_config("krea-3"))

    def test_krea_3_sizes_stay_within_the_billed_tier_area(self):
        # WaveSpeed rounds each side up to 16 and bills per 1,048,576 px, so a
        # size over the tier's area would be billed above the tier price.
        cfg = get_model_config("krea-3")
        for tier, megapixels in (("1K", 1), ("2K", 4)):
            for ratio, size in cfg.image_resolutions[tier].aspect_ratios.items():
                with self.subTest(tier=tier, ratio=ratio):
                    w, h = (int(v) for v in size.split("*"))
                    self.assertEqual((w % 16, h % 16), (0, 0))
                    self.assertLessEqual(w * h, megapixels * 1_048_576)

    # ── Errors ───────────────────────────────────────────────────────────────

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            get_model_config("gpt-4o")  # not in registry

    def test_unknown_sonnet_variant_raises(self):
        with self.assertRaises(ValueError):
            get_model_config("claude-sonnet-99")


# ---------------------------------------------------------------------------
# Pricing calculation tests
# ---------------------------------------------------------------------------


class TestCalculateSessionCostOPG(unittest.TestCase):
    """compute_session_cost with OPG (18 decimals)."""

    def _calc(self, model, input_tokens, output_tokens):
        return _calc_opg(model, input_tokens, output_tokens)

    # ── OpenAI ──────────────────────────────────────────────────────────────

    def test_gpt_4_1_cost(self):
        cost = self._calc("gpt-4.1", 1000, 500)
        expected = _expected_cost_opg("gpt-4.1", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000002 + 500*0.000008 = 0.002 + 0.004 = 0.006 USD = 6e15 wei
        self.assertEqual(cost, 6_000_000_000_000_000)

    def test_gpt_5_mini_cost(self):
        cost = self._calc("gpt-5-mini", 1000, 500)
        expected = _expected_cost_opg("gpt-5-mini", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.00000025 + 500*0.000002 = 0.00025 + 0.001 = 0.00125 USD
        self.assertEqual(cost, 1_250_000_000_000_000)

    def test_o4_mini_cost(self):
        cost = self._calc("o4-mini", 2000, 1000)
        expected = _expected_cost_opg("o4-mini", 2000, 1000)
        self.assertEqual(cost, expected)

    def test_gpt_4_1_mini_cost(self):
        cost = self._calc("gpt-4.1-mini", 1000, 500)
        expected = _expected_cost_opg("gpt-4.1-mini", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.0000004 + 500*0.0000016 = 0.0004 + 0.0008 = 0.0012 USD = 1.2e15 wei
        self.assertEqual(cost, 1_200_000_000_000_000)

    def test_gpt_4_1_nano_cost(self):
        cost = self._calc("gpt-4.1-nano", 1000, 500)
        expected = _expected_cost_opg("gpt-4.1-nano", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.0000001 + 500*0.0000004 = 0.0001 + 0.0002 = 0.0003 USD = 3e14 wei
        self.assertEqual(cost, 300_000_000_000_000)

    def test_o3_cost(self):
        cost = self._calc("o3", 1000, 500)
        expected = _expected_cost_opg("o3", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.00001 + 500*0.00004 = 0.01 + 0.02 = 0.03 USD = 3e16 wei
        self.assertEqual(cost, 30_000_000_000_000_000)

    def test_gpt_5_4_cost(self):
        cost = self._calc("gpt-5.4", 1000, 500)
        expected = _expected_cost_opg("gpt-5.4", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.0000025 + 500*0.000015 = 0.0025 + 0.0075 = 0.01 USD = 1e16 wei
        self.assertEqual(cost, 10_000_000_000_000_000)

    def test_gpt_5_4_mini_cost(self):
        cost = self._calc("gpt-5.4-mini", 1000, 500)
        expected = _expected_cost_opg("gpt-5.4-mini", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.00000075 + 500*0.0000045 = 0.00075 + 0.00225 = 0.003 USD = 3e15 wei
        self.assertEqual(cost, 3_000_000_000_000_000)

    def test_gpt_5_4_nano_cost(self):
        cost = self._calc("gpt-5.4-nano", 1000, 500)
        expected = _expected_cost_opg("gpt-5.4-nano", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.0000002 + 500*0.00000125 = 0.0002 + 0.000625 = 0.000825 USD = 8.25e14 wei
        self.assertEqual(cost, 825_000_000_000_000)

    def test_gpt_5_5_cost(self):
        cost = self._calc("gpt-5.5", 1000, 500)
        expected = _expected_cost_opg("gpt-5.5", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000005 + 500*0.00003 = 0.005 + 0.015 = 0.02 USD = 2e16 wei
        self.assertEqual(cost, 20_000_000_000_000_000)

    def test_gpt_5_6_sol_cost(self):
        cost = self._calc("gpt-5.6-sol", 1000, 500)
        expected = _expected_cost_opg("gpt-5.6-sol", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000005 + 500*0.00003 = 0.005 + 0.015 = 0.02 USD = 2e16 wei
        self.assertEqual(cost, 20_000_000_000_000_000)

    def test_gpt_5_6_alias_cost(self):
        self.assertEqual(
            self._calc("gpt-5.6", 1000, 500),
            self._calc("gpt-5.6-sol", 1000, 500),
        )

    def test_gpt_5_6_terra_cost(self):
        cost = self._calc("gpt-5.6-terra", 1000, 500)
        expected = _expected_cost_opg("gpt-5.6-terra", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.0000025 + 500*0.000015 = 0.0025 + 0.0075 = 0.01 USD = 1e16 wei
        self.assertEqual(cost, 10_000_000_000_000_000)

    def test_gpt_5_6_luna_cost(self):
        cost = self._calc("gpt-5.6-luna", 1000, 500)
        expected = _expected_cost_opg("gpt-5.6-luna", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000001 + 500*0.000006 = 0.001 + 0.003 = 0.004 USD = 4e15 wei
        self.assertEqual(cost, 4_000_000_000_000_000)

    def test_gpt_6_astra_cost(self):
        cost = self._calc("gpt-6-astra", 1000, 500)
        expected = _expected_cost_opg("gpt-6-astra", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.00001 + 500*0.00005 = 0.01 + 0.025 = 0.035 USD = 3.5e16 wei
        self.assertEqual(cost, 35_000_000_000_000_000)

    def test_gpt_6_3_astra_cost(self):
        cost = self._calc("gpt-6.3-astra", 1000, 500)
        expected = _expected_cost_opg("gpt-6.3-astra", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000008 + 500*0.00004 = 0.008 + 0.02 = 0.028 USD = 2.8e16 wei
        self.assertEqual(cost, 28_000_000_000_000_000)

    def test_gpt_6_2_astra_cost(self):
        cost = self._calc("gpt-6.2-astra", 1000, 500)
        expected = _expected_cost_opg("gpt-6.2-astra", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000008 + 500*0.00004 = 0.008 + 0.02 = 0.028 USD = 2.8e16 wei
        self.assertEqual(cost, 28_000_000_000_000_000)

    def test_gpt_6_2_sol_cost(self):
        cost = self._calc("gpt-6.2-sol", 1000, 500)
        expected = _expected_cost_opg("gpt-6.2-sol", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000002 + 500*0.00001 = 0.002 + 0.005 = 0.007 USD = 7e15 wei
        self.assertEqual(cost, 7_000_000_000_000_000)

    def test_gpt_6_sol_cost(self):
        cost = self._calc("gpt-6-sol", 1000, 500)
        expected = _expected_cost_opg("gpt-6-sol", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000002 + 500*0.00001 = 0.002 + 0.005 = 0.007 USD = 7e15 wei
        self.assertEqual(cost, 7_000_000_000_000_000)

    def test_gpt_6_luna_cost(self):
        cost = self._calc("gpt-6-luna", 1000, 500)
        expected = _expected_cost_opg("gpt-6-luna", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.0000001 + 500*0.0000005 = 0.0001 + 0.00025 = 0.00035 USD
        # = 3.5e14 wei
        self.assertEqual(cost, 350_000_000_000_000)

    # ── Anthropic Sonnet ────────────────────────────────────────────────────

    def test_claude_sonnet_4_5_cost(self):
        cost = self._calc("claude-sonnet-4-5", 1000, 500)
        expected = _expected_cost_opg("claude-sonnet-4-5", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000003 + 500*0.000015 = 0.003 + 0.0075 = 0.0105 USD = 10.5e15 wei
        self.assertEqual(cost, 10_500_000_000_000_000)

    def test_claude_sonnet_4_6_cost(self):
        cost = self._calc("claude-sonnet-4-6", 1000, 500)
        self.assertEqual(cost, self._calc("claude-sonnet-4-5", 1000, 500))

    # ── Anthropic Haiku ─────────────────────────────────────────────────────

    def test_claude_haiku_4_5_cost(self):
        cost = self._calc("claude-haiku-4-5", 1000, 500)
        expected = _expected_cost_opg("claude-haiku-4-5", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000001 + 500*0.000005 = 0.001 + 0.0025 = 0.0035 USD = 3.5e15 wei
        self.assertEqual(cost, 3_500_000_000_000_000)

    # ── Anthropic Opus ──────────────────────────────────────────────────────

    def test_claude_opus_4_5_cost(self):
        cost = self._calc("claude-opus-4-5", 1000, 500)
        expected = _expected_cost_opg("claude-opus-4-5", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000005 + 500*0.000025 = 0.005 + 0.0125 = 0.0175 USD = 17.5e15 wei
        self.assertEqual(cost, 17_500_000_000_000_000)

    def test_claude_opus_4_6_cost(self):
        cost = self._calc("claude-opus-4-6", 1000, 500)
        self.assertEqual(cost, self._calc("claude-opus-4-5", 1000, 500))

    def test_claude_opus_4_7_cost(self):
        cost = self._calc("claude-opus-4-7", 1000, 500)
        expected = _expected_cost_opg("claude-opus-4-7", 1000, 500)
        self.assertEqual(cost, expected)
        # Same price tier as opus-4-5/4-6: 1000*0.000005 + 500*0.000025 = 0.0175 USD
        self.assertEqual(cost, 17_500_000_000_000_000)

    def test_claude_opus_5_cost(self):
        cost = self._calc("claude-opus-5", 1000, 500)
        expected = _expected_cost_opg("claude-opus-5", 1000, 500)
        self.assertEqual(cost, expected)
        # Same price tier as opus-4-5/4-6/4-7/4-8: 1000*0.000005 + 500*0.000025 = 0.0175 USD
        self.assertEqual(cost, 17_500_000_000_000_000)

    def test_claude_haiku_5_5_cost(self):
        cost = self._calc("claude-haiku-5-5", 1000, 500)
        expected = _expected_cost_opg("claude-haiku-5-5", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.0000001 + 500*0.0000005 = 0.0001 + 0.00025 = 0.00035 USD = 3.5e14 wei
        self.assertEqual(cost, 350_000_000_000_000)

    def test_claude_sonnet_5_6_cost(self):
        cost = self._calc("claude-sonnet-5-6", 1000, 500)
        expected = _expected_cost_opg("claude-sonnet-5-6", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000002 + 500*0.00001 = 0.007 USD = 7e15 wei
        self.assertEqual(cost, 7_000_000_000_000_000)

    def test_claude_sonnet_5_5_cost(self):
        cost = self._calc("claude-sonnet-5-5", 1000, 500)
        expected = _expected_cost_opg("claude-sonnet-5-5", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000002 + 500*0.00001 = 0.002 + 0.005 = 0.007 USD = 7e15 wei
        self.assertEqual(cost, 7_000_000_000_000_000)

    def test_claude_opus_5_6_cost(self):
        cost = self._calc("claude-opus-5-6", 1000, 500)
        expected = _expected_cost_opg("claude-opus-5-6", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000004 + 500*0.00002 = 0.014 USD = 1.4e16 wei
        self.assertEqual(cost, 14_000_000_000_000_000)

    def test_claude_opus_5_5_cost(self):
        cost = self._calc("claude-opus-5-5", 1000, 500)
        expected = _expected_cost_opg("claude-opus-5-5", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000004 + 500*0.00002 = 0.004 + 0.01 = 0.014 USD = 1.4e16 wei
        self.assertEqual(cost, 14_000_000_000_000_000)

    # ── Anthropic Fable ─────────────────────────────────────────────────────

    def test_claude_fable_5_2_cost(self):
        cost = self._calc("claude-fable-5-2", 1000, 500)
        expected = _expected_cost_opg("claude-fable-5-2", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000008 + 500*0.00004 = 0.008 + 0.02 = 0.028 USD = 2.8e16 wei
        self.assertEqual(cost, 28_000_000_000_000_000)

    def test_claude_fable_5_1_cost(self):
        cost = self._calc("claude-fable-5-1", 1000, 500)
        expected = _expected_cost_opg("claude-fable-5-1", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.00001 + 500*0.00005 = 0.01 + 0.025 = 0.035 USD = 3.5e16 wei
        self.assertEqual(cost, 35_000_000_000_000_000)

    # ── Google Gemini ────────────────────────────────────────────────────────

    def test_gemini_2_5_flash_cost(self):
        cost = self._calc("gemini-2.5-flash", 1000, 500)
        expected = _expected_cost_opg("gemini-2.5-flash", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.0000003 + 500*0.0000025 = 0.0003 + 0.00125 = 0.00155 USD
        self.assertEqual(cost, 1_550_000_000_000_000)

    def test_gemini_2_5_flash_lite_cost(self):
        cost = self._calc("gemini-2.5-flash-lite", 1000, 500)
        expected = _expected_cost_opg("gemini-2.5-flash-lite", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.0000001 + 500*0.0000004 = 0.0001 + 0.0002 = 0.0003 USD
        self.assertEqual(cost, 300_000_000_000_000)

    def test_gemini_2_5_pro_cost(self):
        cost = self._calc("gemini-2.5-pro", 1000, 500)
        expected = _expected_cost_opg("gemini-2.5-pro", 1000, 500)
        self.assertEqual(cost, expected)

    def test_gemini_3_flash_preview_cost(self):
        cost = self._calc("gemini-3-flash-preview", 1000, 500)
        expected = _expected_cost_opg("gemini-3-flash-preview", 1000, 500)
        self.assertEqual(cost, expected)

    def test_gemini_3_1_pro_preview_cost(self):
        cost = self._calc("gemini-3.1-pro-preview", 1000, 500)
        expected = _expected_cost_opg("gemini-3.1-pro-preview", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000002 + 500*0.000012 = 0.002 + 0.006 = 0.008 USD = 8e15 wei
        self.assertEqual(cost, 8_000_000_000_000_000)

    def test_gemini_3_5_flash_lite_cost(self):
        cost = self._calc("gemini-3.5-flash-lite", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("gemini-3.5-flash-lite", 1000, 500))
        self.assertEqual(cost, 1_550_000_000_000_000)

    def test_gemini_3_6_flash_cost(self):
        cost = self._calc("gemini-3.6-flash", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("gemini-3.6-flash", 1000, 500))
        self.assertEqual(cost, 5_250_000_000_000_000)

    def test_gemini_3_7_flash_cost(self):
        cost = self._calc("gemini-3.7-flash", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("gemini-3.7-flash", 1000, 500))
        self.assertEqual(cost, 2_625_000_000_000_000)

    def test_gemini_3_8_flash_cost(self):
        cost = self._calc("gemini-3.8-flash", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("gemini-3.8-flash", 1000, 500))
        self.assertEqual(cost, 2_625_000_000_000_000)

    def test_gemini_nano_banana_3_cost(self):
        # With no text/image split in the usage, the whole completion is billed
        # at the image rate: 1000*0.0000015 + 500*0.00003 = 0.0165 USD.
        cost = self._calc("gemini-nano-banana-3", 1000, 500)
        self.assertEqual(cost, 16_500_000_000_000_000)

    def test_gemini_4_neon_cost(self):
        cost = self._calc("gemini-4-neon", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("gemini-4-neon", 1000, 500))
        self.assertEqual(cost, 10_500_000_000_000_000)

    def test_deepseek_v4_1_flash_1214_abliterated_cost(self):
        cost = self._calc("deepseek-v4.1-flash-1214-abliterated", 1000, 500)
        self.assertEqual(
            cost,
            _expected_cost_opg("deepseek-v4.1-flash-1214-abliterated", 1000, 500),
        )
        self.assertEqual(cost, 900_000_000_000_000)

    def test_gemini_helium_cost(self):
        cost = self._calc("gemini-helium", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("gemini-helium", 1000, 500))
        self.assertEqual(cost, 5_250_000_000_000_000)

    def test_gemini_4_hydrogen_cost(self):
        cost = self._calc("gemini-4-hydrogen", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("gemini-4-hydrogen", 1000, 500))
        self.assertEqual(cost, 5_250_000_000_000_000)

    def test_gemini_4_carbon_cost(self):
        cost = self._calc("gemini-4-carbon", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("gemini-4-carbon", 1000, 500))
        self.assertEqual(cost, 14_000_000_000_000_000)

    def test_gemini_4_argon_cost(self):
        cost = self._calc("gemini-4-argon", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("gemini-4-argon", 1000, 500))
        self.assertEqual(cost, 14_000_000_000_000_000)

    # ── xAI Grok ────────────────────────────────────────────────────────────

    def test_grok_4_7_cost(self):
        cost = self._calc("grok-4.7", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("grok-4.7", 1000, 500))
        self.assertEqual(cost, 5_000_000_000_000_000)

    def test_grok_4_6_cost(self):
        cost = self._calc("grok-4.6", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("grok-4.6", 1000, 500))
        self.assertEqual(cost, 5_000_000_000_000_000)

    def test_grok_4_5_cost(self):
        cost = self._calc("grok-4.5", 1000, 500)
        expected = _expected_cost_opg("grok-4.5", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000002 + 500*0.000006 = 0.002 + 0.003 = 0.005 USD = 5e15 wei
        self.assertEqual(cost, 5_000_000_000_000_000)

    def test_grok_4_5_latest_cost(self):
        self.assertEqual(
            self._calc("grok-4.5-latest", 1000, 500),
            self._calc("grok-4.5", 1000, 500),
        )

    def test_grok_4_cost(self):
        cost = self._calc("grok-4", 1000, 500)
        expected = _expected_cost_opg("grok-4", 1000, 500)
        self.assertEqual(cost, expected)
        # Retired slug, billed by xAI at grok-4.3's rate:
        # 1000*0.00000125 + 500*0.0000025 = 0.00125 + 0.00125 = 0.0025 USD
        self.assertEqual(cost, 2_500_000_000_000_000)

    def test_grok_4_fast_cost(self):
        cost = self._calc("grok-4-fast", 1000, 500)
        expected = _expected_cost_opg("grok-4-fast", 1000, 500)
        self.assertEqual(cost, expected)
        # Retired slug, billed by xAI at grok-4.3's rate:
        # 1000*0.00000125 + 500*0.0000025 = 0.00125 + 0.00125 = 0.0025 USD
        self.assertEqual(cost, 2_500_000_000_000_000)

    def test_grok_4_1_fast_cost(self):
        cost = self._calc("grok-4-1-fast", 1000, 500)
        self.assertEqual(cost, self._calc("grok-4-fast", 1000, 500))

    def test_grok_4_20_reasoning_cost(self):
        cost = self._calc("grok-4.20-reasoning", 1000, 500)
        expected = _expected_cost_opg("grok-4.20-reasoning", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.000002 + 500*0.000006 = 0.002 + 0.003 = 0.005 USD = 5e15 wei
        self.assertEqual(cost, 5_000_000_000_000_000)

    def test_grok_4_20_non_reasoning_cost(self):
        cost = self._calc("grok-4.20-non-reasoning", 1000, 500)
        self.assertEqual(cost, self._calc("grok-4.20-reasoning", 1000, 500))

    def test_grok_code_fast_1_cost(self):
        cost = self._calc("grok-code-fast-1", 1000, 500)
        expected = _expected_cost_opg("grok-code-fast-1", 1000, 500)
        self.assertEqual(cost, expected)
        # Retired slug, billed by xAI at grok-4.3's rate:
        # 1000*0.00000125 + 500*0.0000025 = 0.0025 USD = 2.5e15 wei
        self.assertEqual(cost, 2_500_000_000_000_000)

    def test_grok_3_mini_cost(self):
        cost = self._calc("grok-3-mini", 1000, 500)
        expected = _expected_cost_opg("grok-3-mini", 1000, 500)
        self.assertEqual(cost, expected)

    def test_grok_3_cost(self):
        cost = self._calc("grok-3", 1000, 500)
        expected = _expected_cost_opg("grok-3", 1000, 500)
        self.assertEqual(cost, expected)

    # ── ByteDance (BytePlus ModelArk) ───────────────────────────────────────

    def test_seed_1_6_cost(self):
        cost = self._calc("seed-1.6", 1000, 500)
        expected = _expected_cost_opg("seed-1.6", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.0000008 + 500*0.000008 = 0.0008 + 0.004 = 0.0048 USD = 4.8e15 wei
        self.assertEqual(cost, 4_800_000_000_000_000)

    def test_seed_1_8_cost(self):
        cost = self._calc("seed-1.8", 1000, 500)
        # Same pricing tier as seed-1.6
        self.assertEqual(cost, self._calc("seed-1.6", 1000, 500))

    def test_seed_2_0_lite_cost(self):
        cost = self._calc("seed-2.0-lite", 1000, 500)
        expected = _expected_cost_opg("seed-2.0-lite", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.0000004 + 500*0.0000016 = 0.0004 + 0.0008 = 0.0012 USD = 1.2e15 wei
        self.assertEqual(cost, 1_200_000_000_000_000)

    def test_seed_2_0_lite_cheaper_than_seed_1_6(self):
        lite = self._calc("seed-2.0-lite", 1000, 1000)
        full = self._calc("seed-1.6", 1000, 1000)
        self.assertLess(lite, full)

    def test_deepseek_v4_flash_cost(self):
        cost = self._calc("deepseek-v4-flash", 1000, 500)
        expected = _expected_cost_opg("deepseek-v4-flash", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.00000014 + 500*0.00000028 = 0.00014 + 0.00014 = 0.00028 USD
        self.assertEqual(cost, 280_000_000_000_000)

    def test_deepseek_v4_pro_cost(self):
        cost = self._calc("deepseek-v4-pro", 1000, 500)
        expected = _expected_cost_opg("deepseek-v4-pro", 1000, 500)
        self.assertEqual(cost, expected)
        # 1000*0.00000055 + 500*0.000002 = 0.00055 + 0.001 = 0.00155 USD
        self.assertEqual(cost, 1_550_000_000_000_000)

    # ── OpenRouter ─────────────────────────────────────────────────────────

    def test_kimi_k3_2_flash_cost(self):
        cost = self._calc("kimi-k3.2-flash", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("kimi-k3.2-flash", 1000, 500))
        # 1000*0.0000003 + 500*0.0000012 = 0.0003 + 0.0006 = 0.0009 USD
        self.assertEqual(cost, 900_000_000_000_000)

    def test_hy4_1_flash_cost(self):
        cost = self._calc("hy4.1-flash", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("hy4.1-flash", 1000, 500))
        # 1000*0.00000007 + 500*0.000000281 = 0.00007 + 0.0001405 = 0.0002105 USD
        self.assertEqual(cost, 210_500_000_000_000)

    def test_hy4_flash_cost(self):
        cost = self._calc("hy4-flash", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("hy4-flash", 1000, 500))
        # 1000*0.00000007 + 500*0.000000281 = 0.00007 + 0.0001405 = 0.0002105 USD
        self.assertEqual(cost, 210_500_000_000_000)

    def test_abliterated_large_v2_cost(self):
        # 1000*0.000003 + 500*0.000005 = 0.003 + 0.0025 = 0.0055 USD
        self.assertEqual(
            self._calc("abliterated-model-large-v2", 1000, 500),
            5_500_000_000_000_000,
        )

    def test_kimi_k3_1_pro_abliterated_cost(self):
        # 1000*0.0000015 + 500*0.000003 = 0.0015 + 0.0015 = 0.003 USD
        self.assertEqual(
            self._calc("kimi-k3.1-pro-abliterated", 1000, 500),
            3_000_000_000_000_000,
        )
        self.assertEqual(
            self._calc("kimi-k3.1-pro", 1000, 500),
            3_000_000_000_000_000,
        )

    def test_glm_5_4_abliterated_cost(self):
        # 1000*0.0000012 + 500*0.0000022 = 0.0012 + 0.0011 = 0.0023 USD
        self.assertEqual(
            self._calc("glm-5.4-abliterated", 1000, 500),
            2_300_000_000_000_000,
        )

    def test_qwen4_35b_abliterated_cost(self):
        # 1000*0.00000005 + 500*0.00000016 = 0.00005 + 0.00008 = 0.00013 USD
        self.assertEqual(
            self._calc("qwen4-35b-abliterated", 1000, 500),
            130_000_000_000_000,
        )

    def test_deepseek_v4_1_flash_abliterated_fast_cost(self):
        # 1000*0.00000012 + 500*0.00000045 = 0.00012 + 0.000225 = 0.000345 USD
        self.assertEqual(
            self._calc("deepseek-v4.1-flash-abliterated-fast", 1000, 500),
            345_000_000_000_000,
        )

    def test_deepseek_v4_1_flash_abliterated_cost(self):
        # 1000*0.0000003 + 500*0.0000012 = 0.0003 + 0.0006 = 0.0009 USD
        self.assertEqual(
            self._calc("deepseek-v4.1-flash-abliterated", 1000, 500),
            900_000_000_000_000,
        )

    def test_deepseek_v4_1_flash_abliterated_refuseless_cost(self):
        # 1000*0.0000003 + 500*0.0000012 = 0.0003 + 0.0006 = 0.0009 USD
        self.assertEqual(
            self._calc("deepseek-v4.1-flash-abliterated-refuseless", 1000, 500),
            900_000_000_000_000,
        )

    def test_aion_3_5_cost(self):
        # 1000*0.000003 + 500*0.000006 = 0.003 + 0.003 = 0.006 USD
        self.assertEqual(
            self._calc("aion-3.5", 1000, 500),
            6_000_000_000_000_000,
        )

    def test_ergo_1_0_cost(self):
        cost = self._calc("ergo-1.0", 1000, 500)
        self.assertEqual(cost, _expected_cost_opg("ergo-1.0", 1000, 500))
        # 1000*0.000001 + 500*0.000003 = 0.001 + 0.0015 = 0.0025 USD
        self.assertEqual(cost, 2_500_000_000_000_000)

    def test_hy4_cost(self):
        # 1000*0.000000834 + 500*0.000002501 = 0.000834 + 0.0012505 = 0.0020845 USD
        self.assertEqual(
            self._calc("hy4", 1000, 500),
            2_084_500_000_000_000,
        )

    # ── Haiku is cheaper than Sonnet ────────────────────────────────────────

    def test_haiku_cheaper_than_sonnet(self):
        haiku = self._calc("claude-haiku-4-5", 1000, 1000)
        sonnet = self._calc("claude-sonnet-4-5", 1000, 1000)
        self.assertLess(haiku, sonnet)

    def test_gemini_flash_lite_cheaper_than_flash(self):
        lite = self._calc("gemini-2.5-flash-lite", 1000, 1000)
        flash = self._calc("gemini-2.5-flash", 1000, 1000)
        self.assertLess(lite, flash)

    def test_grok_4_3_cheaper_than_grok_4_6(self):
        # grok-4 / grok-4-fast were retired on 2026-05-15 and both now bill at
        # grok-4.3's rate, so the old fast-vs-full comparison is vacuous. The
        # live tiers still hold this ordering.
        cheap = self._calc("grok-4.3", 1000, 1000)
        flagship = self._calc("grok-4.6", 1000, 1000)
        self.assertLess(cheap, flagship)


class TestCalculateSessionCostEdgeCases(unittest.TestCase):
    """Edge cases for compute_session_cost."""

    def test_zero_tokens_returns_zero(self):
        self.assertEqual(_calc_opg("claude-sonnet-4-5", 0, 0), 0)

    def test_unknown_model_returns_none(self):
        # gpt-4o is not in the registry — get_model_config raises, caught and
        # returned as None.
        self.assertEqual(_calc_opg("gpt-4o", 100, 100), -1)

    def test_rounding_ceiling(self):
        """Fractional token costs are always rounded UP."""
        # 1 output token of Haiku: 0.000005 USD = 5e12 wei — exact
        self.assertEqual(_calc_opg("claude-haiku-4-5", 0, 1), 5_000_000_000_000)
        # 1 input token of Gemini Flash Lite: 0.0000001 USD = 1e11 wei — exact
        self.assertEqual(_calc_opg("gemini-2.5-flash-lite", 1, 0), 100_000_000_000)

    def test_model_name_case_insensitive(self):
        self.assertEqual(
            _calc_opg("claude-sonnet-4-5", 100, 100),
            _calc_opg("CLAUDE-SONNET-4-5", 100, 100),
        )


# ---------------------------------------------------------------------------
# Prompt-cache billing
# ---------------------------------------------------------------------------


def _calc_cached_usd(model: str, usage: dict) -> Decimal:
    """Settled USD for a usage object carrying cache counts (OPG at $1)."""
    fake_feed = SimpleNamespace(get_price=lambda: _OPG_PRICE_USD)
    with patch("tee_gateway.price_feed.get_price_feed", return_value=fake_feed):
        result = compute_session_cost(model, usage)
    assert result is not None
    return result.cost_usd


class TestPromptCacheBilling(unittest.TestCase):
    """Cached input is part of prompt_tokens and billed at the cache rates."""

    def test_aion_cache_hit_billed_at_cache_read_rate(self):
        # A long chat turn: 70,000 of 73,141 input tokens from the cache.
        # 3,141*$3/M + 70,000*$0.75/M + 2,141*$6/M
        # = 0.009423 + 0.0525 + 0.012846 = 0.074769 USD
        usage = {
            "prompt_tokens": 73141,
            "completion_tokens": 2141,
            "cache_read_tokens": 70000,
        }
        self.assertEqual(_calc_cached_usd("aion-3.5", usage), Decimal("0.074769"))

    def test_no_cache_counts_bills_full_input(self):
        # Same turn with nothing cached: 73,141*$3/M + 2,141*$6/M = 0.232269
        usage = {"prompt_tokens": 73141, "completion_tokens": 2141}
        self.assertEqual(_calc_cached_usd("aion-3.5", usage), Decimal("0.232269"))

    def test_anthropic_cache_write_and_read(self):
        # Opus 5: 1,000 uncached at $5/M, 8,000 read at $0.50/M,
        # 1,000 written at $6.25/M, 500 out at $25/M
        # = 0.005 + 0.004 + 0.00625 + 0.0125 = 0.02775 USD
        usage = {
            "prompt_tokens": 10000,
            "completion_tokens": 500,
            "cache_read_tokens": 8000,
            "cache_write_tokens": 1000,
        }
        self.assertEqual(_calc_cached_usd("claude-opus-5", usage), Decimal("0.02775"))

    def test_model_without_cache_rate_bills_cached_at_input_rate(self):
        # o3 has no published cache price any more: cached tokens bill as input.
        cached = {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "cache_read_tokens": 900,
        }
        plain = {"prompt_tokens": 1000, "completion_tokens": 500}
        self.assertIsNone(get_model_config("o3").cache_read_price_usd)
        self.assertEqual(_calc_cached_usd("o3", cached), _calc_cached_usd("o3", plain))

    def test_openai_cache_prices_match_published_rates(self):
        """Standard-tier "Cached input" and "Short context 30m write" per MTok
        (developers.openai.com/api/docs/pricing). Models before GPT-5.6 charge
        no write premium, so they register no write price."""
        per_mtok = {
            "gpt-4.1": ("0.50", None),
            "gpt-4.1-mini": ("0.10", None),
            "gpt-5.2": ("0.175", None),
            "gpt-5.4": ("0.25", None),
            "gpt-5.4-mini": ("0.075", None),
            "gpt-5.4-nano": ("0.02", None),
            "gpt-5.5": ("0.50", None),
            "gpt-5.6-sol": ("0.50", "6.25"),
            "gpt-5.6-terra": ("0.20", "2.50"),
            "gpt-5.6-luna": ("0.02", "0.25"),
            "gpt-6-astra": ("1.00", "12.50"),
            "gpt-6-sol": ("0.20", "2.50"),
            "gpt-6-luna": ("0.01", "0.125"),
            "gpt-6.3-astra": ("0.40", "10.00"),
            "gpt-6.2-astra": ("0.40", "10.00"),
            "gpt-6.2-sol": ("0.10", "2.50"),
        }
        mtok = Decimal(1_000_000)
        for name, (read, write) in per_mtok.items():
            with self.subTest(model=name):
                cfg = get_model_config(name)
                self.assertEqual(cfg.cache_read_price_usd, Decimal(read) / mtok)
                if write is None:
                    self.assertIsNone(cfg.cache_write_price_usd)
                else:
                    self.assertEqual(cfg.cache_write_price_usd, Decimal(write) / mtok)

    def test_gpt_cache_hit_billed_at_cached_input_rate(self):
        # gpt-4.1: 1,000 uncached at $2/M, 9,000 cached at $0.50/M,
        # 500 out at $8/M = 0.002 + 0.0045 + 0.004 = 0.0105 USD
        usage = {
            "prompt_tokens": 10000,
            "completion_tokens": 500,
            "cache_read_tokens": 9000,
        }
        self.assertEqual(_calc_cached_usd("gpt-4.1", usage), Decimal("0.0105"))

    def test_gpt_5_6_cache_write_billed_at_1_25x_input(self):
        # gpt-5.6-sol: 1,000 uncached at $5/M, 8,000 read at $0.50/M,
        # 1,000 written at $6.25/M, 500 out at $30/M
        # = 0.005 + 0.004 + 0.00625 + 0.015 = 0.03025 USD
        usage = {
            "prompt_tokens": 10000,
            "completion_tokens": 500,
            "cache_read_tokens": 8000,
            "cache_write_tokens": 1000,
        }
        self.assertEqual(_calc_cached_usd("gpt-5.6-sol", usage), Decimal("0.03025"))

    def test_cache_counts_clamped_to_prompt_tokens(self):
        # A malformed usage object claiming more cached tokens than were sent
        # bills every prompt token conservatively (writes ahead of reads, never
        # fewer tokens than were sent).
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 0,
            "cache_read_tokens": 5000,
            "cache_write_tokens": 5000,
        }
        # Claude Opus 5: write ($6.25/M) wins over read ($0.50/M) when clamping.
        self.assertEqual(_calc_cached_usd("claude-opus-5", usage), Decimal("0.00625"))
        # Read-only overflow still clamps to prompt_tokens at the cache-read rate.
        read_overflow = {
            "prompt_tokens": 1000,
            "completion_tokens": 0,
            "cache_read_tokens": 5000,
            "cache_write_tokens": 0,
        }
        # 1,000 * $0.75/M
        self.assertEqual(
            _calc_cached_usd("aion-3.5", read_overflow), Decimal("0.00075")
        )

    def test_grok_cache_hit_billed_at_cached_input_rate(self):
        # Grok 4.7: 2,000 uncached at $2/M, 8,000 cached at $0.50/M,
        # 500 out at $6/M = 0.004 + 0.004 + 0.003 = 0.011 USD
        usage = {
            "prompt_tokens": 10000,
            "completion_tokens": 500,
            "cache_read_tokens": 8000,
        }
        self.assertEqual(_calc_cached_usd("grok-4.7", usage), Decimal("0.011"))

    def test_grok_long_context_tier_doubles_cached_and_uncached(self):
        # xAI doubles all rates at >= 200,000 prompt tokens (counting cached).
        # At 199,999 (all cached): 199,999 * $0.50/M + 1,000 * $6/M
        below = {
            "prompt_tokens": 199_999,
            "completion_tokens": 1_000,
            "cache_read_tokens": 199_999,
        }
        self.assertEqual(
            _calc_cached_usd("grok-4.7", below),
            Decimal("199999") * Decimal("0.0000005") + Decimal("0.006"),
        )
        # At 200,000 (50k uncached, 150k cached, 1k out):
        # 2 * (50k*$2/M + 150k*$0.50/M + 1k*$6/M)
        # = 2 * (0.10 + 0.075 + 0.006) = 0.362 USD
        at_threshold = {
            "prompt_tokens": 200_000,
            "completion_tokens": 1_000,
            "cache_read_tokens": 150_000,
        }
        self.assertEqual(_calc_cached_usd("grok-4.7", at_threshold), Decimal("0.362"))

    def test_claude_haiku_5_5_long_context_tier_5x_above_100k(self):
        # Anthropic Haiku 5.5 bills 5x above 100,000 prompt tokens (inclusive
        # of cache reads and writes).
        # At 100,000: base tier (20k uncached, 70k read, 10k write, 1k out)
        # = 20k*$0.10/M + 70k*$0.01/M + 10k*$0.125/M + 1k*$0.50/M
        # = 0.002 + 0.0007 + 0.00125 + 0.0005 = 0.00445 USD
        at_limit = {
            "prompt_tokens": 100_000,
            "completion_tokens": 1_000,
            "cache_read_tokens": 70_000,
            "cache_write_tokens": 10_000,
        }
        self.assertEqual(
            _calc_cached_usd("claude-haiku-5-5", at_limit), Decimal("0.00445")
        )
        # At 100,001: 5x all rates -> 5 * (20,001*$0.10/M + 70k*$0.01/M +
        # 10k*$0.125/M + 1k*$0.50/M) = 5 * 0.0044501 = 0.0222505 USD
        above_limit = {
            "prompt_tokens": 100_001,
            "completion_tokens": 1_000,
            "cache_read_tokens": 70_000,
            "cache_write_tokens": 10_000,
        }
        self.assertEqual(
            _calc_cached_usd("claude-haiku-5-5", above_limit), Decimal("0.0222505")
        )

    def test_retired_grok_slugs_cache_at_grok_4_3_rate(self):
        """xAI bills every retired slug at grok-4.3's rates, cached input too."""
        grok_4_3 = get_model_config("grok-4.3")
        for name in ("grok-4", "grok-4-fast", "grok-code-fast-1", "grok-3"):
            with self.subTest(model=name):
                cfg = get_model_config(name)
                self.assertEqual(
                    cfg.cache_read_price_usd, grok_4_3.cache_read_price_usd
                )
                self.assertEqual(
                    cfg.long_context_threshold, grok_4_3.long_context_threshold
                )
                self.assertEqual(
                    cfg.long_context_multiplier, grok_4_3.long_context_multiplier
                )

    def test_cache_prices_are_plausible(self):
        """A cache read is cheaper than input and than a cache write, and no
        cache price is per MTok. Catches a price entered in the wrong unit
        or the read and write rates swapped."""
        for model in SupportedModel:
            cfg = model.value
            with self.subTest(model=model.name):
                read, write = cfg.cache_read_price_usd, cfg.cache_write_price_usd
                if read is not None:
                    self.assertLess(read, cfg.input_price_usd)
                if write is not None:
                    self.assertLess(write, Decimal("0.001"))
                    if read is not None:
                        self.assertLess(read, write)
                if (
                    cfg.long_context_threshold is not None
                    or cfg.long_context_multiplier is not None
                ):
                    self.assertIsNotNone(cfg.long_context_threshold)
                    self.assertIsNotNone(cfg.long_context_multiplier)
                    self.assertGreater(cfg.long_context_threshold, 0)
                    self.assertGreater(cfg.long_context_multiplier, Decimal(1))


class TestProviderReportedCost(unittest.TestCase):
    """Exact USD cost reported by OpenRouter (usage.cost) and xAI
    (usage.cost_in_usd_ticks) takes precedence over registry token math."""

    def test_openrouter_provider_cost_used_verbatim(self):
        usage = {
            "prompt_tokens": 1_000,
            "completion_tokens": 500,
            "provider_cost_usd": Decimal("0.004321"),
        }
        self.assertEqual(
            _calc_cached_usd("deepseek-v4-pro", usage), Decimal("0.004321")
        )

    def test_xai_provider_cost_used_verbatim(self):
        usage = {
            "prompt_tokens": 250_000,
            "completion_tokens": 1_000,
            "cache_read_tokens": 200_000,
            "provider_cost_usd": Decimal("0.1875"),
        }
        self.assertEqual(_calc_cached_usd("grok-4.7", usage), Decimal("0.1875"))

    def test_invalid_or_non_positive_provider_cost_falls_back_to_registry(self):
        base_usage = {"prompt_tokens": 1_000, "completion_tokens": 1_000}
        registry_usd = _calc_cached_usd("grok-4.7", base_usage)
        for bad in (
            Decimal("0"),
            Decimal("-0.01"),
            Decimal("NaN"),
            Decimal("Infinity"),
            "not-a-number",
            None,
        ):
            with self.subTest(provider_cost_usd=bad):
                usage = dict(base_usage, provider_cost_usd=bad)
                self.assertEqual(_calc_cached_usd("grok-4.7", usage), registry_usd)

    def test_flat_per_image_billing_ignores_provider_cost_usd(self):
        fake_feed = SimpleNamespace(get_price=lambda: _OPG_PRICE_USD)
        with patch("tee_gateway.price_feed.get_price_feed", return_value=fake_feed):
            result = compute_session_cost(
                "grok-2-image",
                {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "provider_cost_usd": Decimal("999"),
                },
                image_count=2,
            )
        assert result is not None
        self.assertEqual(result.cost_usd, Decimal("0.04"))


if __name__ == "__main__":
    unittest.main()
