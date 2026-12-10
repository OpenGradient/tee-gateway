"""Regression tests for native-image-generation billing.

Gemini image-output models (e.g. ``gemini-2.5-flash-image``) bill each generated
image as ~1290 output tokens reported in ``candidates_token_count``. Our billing
relies on ``google_provider.extract_google_usage`` folding ``candidates_token_count``
and ``thoughts_token_count`` into ``completion_tokens`` while breaking out
``reasoning_tokens``. Google bills output at TWO rates — image-modality tokens at
``image_output_price_usd`` and text/thinking at the cheaper ``output_price_usd`` —
so billing splits ``completion_tokens`` using ``reasoning_tokens``: thinking is
charged at the text rate, the rest (image + any caption) at the image rate.

No network or API key required — we construct a synthetic Gemini response object
and inject a stub price feed.
"""

import unittest
from decimal import Decimal
from unittest.mock import MagicMock

from google.genai.types import GenerateContentResponse

from tee_gateway.model_registry import get_model_config
from tee_gateway.price_feed import get_price_feed, set_price_feed
from tee_gateway.pricing import compute_session_cost
from tee_gateway.providers.google_provider import extract_google_usage

IMAGE_MODEL = "gemini-2.5-flash-image"
# Google's fixed image-output token count for a standard 1024x1024 image.
IMAGE_TOKENS = 1290


def _gemini_image_response(
    *, candidates_tokens: int, thoughts_tokens: int = 0, prompt_tokens: int = 9
) -> GenerateContentResponse:
    """Build a synthetic Gemini response: a caption part + an inline image part,
    with image output accounted for in ``candidates_token_count``."""
    return GenerateContentResponse.model_validate(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "Here is your image."},
                            {
                                "inline_data": {
                                    "mime_type": "image/png",
                                    "data": "aGVsbG8=",  # "hello"
                                }
                            },
                        ],
                    },
                    "finish_reason": "STOP",
                }
            ],
            "usage_metadata": {
                "prompt_token_count": prompt_tokens,
                "candidates_token_count": candidates_tokens,
                "thoughts_token_count": thoughts_tokens,
                "total_token_count": prompt_tokens
                + candidates_tokens
                + thoughts_tokens,
            },
        }
    )


class TestGoogleImageTokenFolding(unittest.TestCase):
    """The google-genai usage mapping our billing depends on."""

    def test_image_tokens_fold_into_completion_tokens(self):
        resp = _gemini_image_response(candidates_tokens=IMAGE_TOKENS)
        usage = extract_google_usage(resp.usage_metadata)

        self.assertIsNotNone(usage)
        assert usage is not None
        # The 1290 image tokens land in completion_tokens.
        self.assertEqual(usage["completion_tokens"], IMAGE_TOKENS)
        self.assertEqual(usage["prompt_tokens"], 9)

    def test_thought_tokens_are_added_to_completion_tokens(self):
        # google_provider adds thoughts_token_count on top of candidates_token_count.
        resp = _gemini_image_response(
            candidates_tokens=IMAGE_TOKENS, thoughts_tokens=50
        )
        usage = extract_google_usage(resp.usage_metadata)

        self.assertIsNotNone(usage)
        assert usage is not None
        self.assertEqual(usage["completion_tokens"], IMAGE_TOKENS + 50)
        self.assertEqual(usage["reasoning_tokens"], 50)


class TestImageBilling(unittest.TestCase):
    """The folded completion_tokens actually translate into a charge."""

    def setUp(self):
        self._prev_feed = None
        try:
            self._prev_feed = get_price_feed()
        except RuntimeError:
            self._prev_feed = None
        # 1 OPG == 1 USD keeps the OPG<->USD reconciliation arithmetic trivial.
        stub = MagicMock()
        stub.get_price.return_value = Decimal("1")
        set_price_feed(stub)

    def tearDown(self):
        if self._prev_feed is not None:
            set_price_feed(self._prev_feed)

    def _usage_dict(self, response: GenerateContentResponse) -> dict:
        """Mirror how chat_controller bills: extract_google_usage carries reasoning."""
        usage = extract_google_usage(response.usage_metadata)
        assert usage is not None
        return usage

    def test_generated_image_is_charged_at_image_rate(self):
        resp = _gemini_image_response(candidates_tokens=IMAGE_TOKENS)
        cost = compute_session_cost(IMAGE_MODEL, self._usage_dict(resp))

        self.assertIsNotNone(cost)
        assert cost is not None
        # No thinking: all 1290 output tokens are image-modality, billed at the
        # image rate (NOT the cheaper text/thinking output_price_usd).
        cfg = get_model_config(IMAGE_MODEL)
        self.assertIsNotNone(cfg.image_output_price_usd)
        assert cfg.image_output_price_usd is not None
        expected = (Decimal(9) * cfg.input_price_usd) + (
            Decimal(IMAGE_TOKENS) * cfg.image_output_price_usd
        )
        # settled_usd rounds the OPG integer up, so it is >= raw by at most one
        # smallest unit (1e-18 USD here) — assert effectively-equal.
        self.assertAlmostEqual(cost.cost_usd, expected, places=9)
        self.assertGreater(cost.cost_opg, 0)

    def test_thinking_tokens_billed_at_text_rate(self):
        """Thinking tokens are charged at output_price_usd, image at image rate."""
        thoughts = 800
        resp = _gemini_image_response(
            candidates_tokens=IMAGE_TOKENS, thoughts_tokens=thoughts
        )
        usage = self._usage_dict(resp)
        # google_provider folds thoughts into completion_tokens and breaks them out.
        self.assertEqual(usage["reasoning_tokens"], thoughts)

        cost = compute_session_cost(IMAGE_MODEL, usage)
        self.assertIsNotNone(cost)
        assert cost is not None

        cfg = get_model_config(IMAGE_MODEL)
        assert cfg.image_output_price_usd is not None
        expected = (
            (Decimal(9) * cfg.input_price_usd)
            + (Decimal(IMAGE_TOKENS) * cfg.image_output_price_usd)
            + (Decimal(thoughts) * cfg.output_price_usd)
        )
        self.assertAlmostEqual(cost.cost_usd, expected, places=9)

    def test_thinking_is_cheaper_than_billing_all_at_image_rate(self):
        """Regression: thinking tokens must not be billed at the image rate."""
        thoughts = 800
        resp = _gemini_image_response(
            candidates_tokens=IMAGE_TOKENS, thoughts_tokens=thoughts
        )
        cost = compute_session_cost(IMAGE_MODEL, self._usage_dict(resp))

        cfg = get_model_config(IMAGE_MODEL)
        assert cfg.image_output_price_usd is not None
        # The old (buggy) behavior billed every output token at the image rate.
        all_at_image_rate = (Decimal(9) * cfg.input_price_usd) + (
            Decimal(IMAGE_TOKENS + thoughts) * cfg.image_output_price_usd
        )
        self.assertIsNotNone(cost)
        assert cost is not None
        self.assertLess(cost.cost_usd, all_at_image_rate)

    def test_more_images_cost_more(self):
        """Cost scales with image tokens — not a flat per-request fee."""
        one = _gemini_image_response(candidates_tokens=IMAGE_TOKENS)
        two = _gemini_image_response(candidates_tokens=IMAGE_TOKENS * 2)
        cost_one = compute_session_cost(IMAGE_MODEL, self._usage_dict(one))
        cost_two = compute_session_cost(IMAGE_MODEL, self._usage_dict(two))

        self.assertIsNotNone(cost_one)
        self.assertIsNotNone(cost_two)
        assert cost_one is not None and cost_two is not None
        self.assertGreater(cost_two.cost_opg, cost_one.cost_opg)


if __name__ == "__main__":
    unittest.main()
