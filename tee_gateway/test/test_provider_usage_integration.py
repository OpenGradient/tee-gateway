"""Live provider response-parsing, usage, and billing integration tests.

These tests make real, billable requests to representative baseline, newer,
and image models. They are excluded from normal test runs unless enabled:

    RUN_PROVIDER_INTEGRATION_TESTS=1 OPENAI_API_KEY=... ... \
        uv run --group test pytest \
        tee_gateway/test/test_provider_usage_integration.py -v

The tests exercise the same chat-controller and OHTTP billing projection paths
used by the gateway. They do not exercise HPKE or x402 settlement. A complete
run currently makes text and image requests in both response modes and can be
materially more expensive than the unit suite.
"""

from __future__ import annotations

import base64
import json
import os
import time
import unittest
import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, cast
from unittest.mock import MagicMock, patch

from tee_gateway import image_generation
from tee_gateway.config import ProviderConfig
from tee_gateway.controllers import chat_controller, ohttp_controller
from tee_gateway.llm_backend import invoke_chat, set_provider_config, stream_chat
from tee_gateway.model_registry import get_model_config
from tee_gateway.models import (
    ChatCompletionRequestAssistantMessage,
    ChatCompletionRequestSystemMessage,
    ChatCompletionRequestUserMessage,
)
from tee_gateway.models.create_chat_completion_request import (
    CreateChatCompletionRequest,
)
from tee_gateway.price_feed import set_price_feed
from tee_gateway.pricing import compute_session_cost

if os.getenv("RUN_PROVIDER_INTEGRATION_TESTS") != "1":
    raise unittest.SkipTest(
        "Set RUN_PROVIDER_INTEGRATION_TESTS=1 to run live provider tests"
    )


@dataclass(frozen=True)
class _ProviderCase:
    provider: str
    model: str
    secret_name: str


PROVIDER_SMOKE_MODELS = (
    _ProviderCase("OpenAI", "gpt-4.1-nano", "OPENAI_API_KEY"),
    _ProviderCase("Anthropic", "claude-haiku-4-5", "ANTHROPIC_API_KEY"),
    _ProviderCase("Google", "gemini-3.5-flash-lite", "GOOGLE_API_KEY"),
    _ProviderCase("xAI", "grok-4.3", "XAI_API_KEY"),
    _ProviderCase("ByteDance", "deepseek-v4-flash", "ARK_API_KEY"),
    _ProviderCase("OpenRouter", "hy3", "OPENROUTER_API_KEY"),
    _ProviderCase("Z.ai", "glm-5.2", "ZAI_API_KEY"),
    _ProviderCase(
        "abliteration.ai", "abliterated-model-large-v2", "ABLITERATION_API_KEY"
    ),
)

# The newest model per provider — one each, so the run stays cheap. Replace a
# provider's entry when a newer model is registered, so a dispatch of this
# suite exercises what actually shipped rather than last quarter's flagship.
NEW_CHAT_MODELS = (
    _ProviderCase("OpenAI", "gpt-6-astra", "OPENAI_API_KEY"),
    _ProviderCase("Anthropic", "claude-fable-5-1", "ANTHROPIC_API_KEY"),
    _ProviderCase("Google", "gemini-3.8-flash", "GOOGLE_API_KEY"),
    _ProviderCase("xAI", "grok-4.5", "XAI_API_KEY"),
    _ProviderCase("ByteDance", "seed-2.0-lite", "ARK_API_KEY"),
    _ProviderCase("OpenRouter", "hy3", "OPENROUTER_API_KEY"),
)

IMAGE_MODELS = (
    _ProviderCase("OpenAI", "gpt-image-2", "OPENAI_API_KEY"),
    _ProviderCase("Google", "gemini-3.1-flash-image", "GOOGLE_API_KEY"),
    _ProviderCase("xAI", "grok-imagine-image", "XAI_API_KEY"),
    _ProviderCase("ByteDance", "seedream-5.0-lite", "ARK_API_KEY"),
    _ProviderCase("Z.ai", "glm-image", "ZAI_API_KEY"),
    _ProviderCase("WaveSpeed", "qwen-image-3.0-pro", "WAVESPEED_API_KEY"),
)

CHAT_MODELS = PROVIDER_SMOKE_MODELS + NEW_CHAT_MODELS
ALL_LIVE_MODELS = CHAT_MODELS + IMAGE_MODELS
ALL_PROVIDER_SECRETS = tuple(sorted({case.secret_name for case in ALL_LIVE_MODELS}))


def _has_key(secret_name: str) -> bool:
    return bool(os.getenv(secret_name))


_configured_secrets = [name for name in ALL_PROVIDER_SECRETS if _has_key(name)]
if not _configured_secrets:
    raise RuntimeError(
        "No provider API keys configured. Set at least one of: "
        + ", ".join(ALL_PROVIDER_SECRETS)
    )


class _FixedPriceFeed:
    """Deterministic OPG/USD price for testing cost projection."""

    def get_price(self) -> Decimal:
        return Decimal("0.20")


def _chat_request(*, model: str, stream: bool) -> CreateChatCompletionRequest:
    return CreateChatCompletionRequest(
        model=model,
        messages=[
            ChatCompletionRequestUserMessage(
                role="user",
                content="Reply with exactly: OK",
            )
        ],
        max_tokens=512,
        temperature=0,
        stream=stream,
    )


def _image_request(*, model: str, stream: bool) -> CreateChatCompletionRequest:
    return CreateChatCompletionRequest(
        model=model,
        messages=[
            ChatCompletionRequestUserMessage(
                role="user",
                content="Create a simple solid red square on a white background.",
            )
        ],
        max_tokens=4096,
        temperature=0,
        stream=stream,
    )


def _assert_positive_cost(test: unittest.TestCase, response: dict) -> dict[str, Any]:
    cost = cast(dict[str, Any], response.get("opengradient"))
    test.assertIsInstance(cost, dict, response)
    for field in ("cost_opg", "cost_usd", "opg_price_usd"):
        test.assertIn(field, cost, response)
        test.assertNotIn(cost[field], (None, ""), response)

    cost_opg = int(cost["cost_opg"])
    cost_usd = Decimal(cost["cost_usd"])
    opg_price_usd = Decimal(cost["opg_price_usd"])
    test.assertGreater(cost_opg, 0)
    test.assertGreater(cost_usd, 0)
    test.assertGreater(opg_price_usd, 0)
    test.assertEqual(
        cost_usd,
        (Decimal(cost_opg) / (Decimal(10) ** 18)) * opg_price_usd,
    )
    return cost


def _assert_usage_and_cost(test: unittest.TestCase, response: dict, model: str) -> None:
    usage = cast(dict[str, Any], response.get("usage"))
    test.assertIsInstance(usage, dict, response)
    test.assertGreater(usage["prompt_tokens"], 0)
    test.assertGreater(usage["completion_tokens"], 0)
    test.assertGreaterEqual(
        usage["total_tokens"],
        usage["prompt_tokens"] + usage["completion_tokens"],
    )

    cost = _assert_positive_cost(test, response)
    cfg = get_model_config(model)
    if cfg.provider in ("openrouter", "x-ai"):
        # OpenRouter (usage.cost) and xAI (usage.cost_in_usd_ticks) report the
        # exact USD charged by the provider, which compute_session_cost uses
        # verbatim instead of local registry token math (so dynamic OpenRouter
        # routing or provider-side rate updates won't match local registry math
        # to 1e-12). _assert_positive_cost already verified > 0 and OPG<->USD.
        return
    details = usage.get("prompt_tokens_details") or {}
    in_tok = usage["prompt_tokens"]
    write_tok = min(in_tok, int(details.get("cache_write_tokens") or 0))
    read_tok = min(in_tok - write_tok, int(details.get("cached_tokens") or 0))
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
    raw_token_cost = (
        Decimal(uncached_tok) * cfg.input_price_usd
        + Decimal(read_tok) * read_price
        + Decimal(write_tok) * write_price
        + Decimal(usage["completion_tokens"]) * cfg.output_price_usd
    )
    if (
        cfg.long_context_threshold is not None
        and cfg.long_context_multiplier is not None
        and in_tok >= cfg.long_context_threshold
    ):
        raw_token_cost *= cfg.long_context_multiplier
    settled_cost = Decimal(cost["cost_usd"])
    test.assertGreaterEqual(settled_cost, raw_token_cost)
    test.assertLess(settled_cost - raw_token_cost, Decimal("0.000000000001"))


def _assert_cost_headers(test: unittest.TestCase, response: dict) -> None:
    headers = ohttp_controller._extract_cost_headers(
        json.dumps(response).encode("utf-8")
    )
    test.assertEqual(
        headers["X-Inference-Cost-USD"], response["opengradient"]["cost_usd"]
    )
    test.assertEqual(
        headers["X-Inference-Cost-OPG"], response["opengradient"]["cost_opg"]
    )


def _assert_images(test: unittest.TestCase, images: Any) -> None:
    test.assertIsInstance(images, list)
    test.assertGreater(len(images), 0, images)
    for image in images:
        test.assertIsInstance(image, str)
        header, separator, encoded = image.partition(",")
        test.assertTrue(separator, image[:100])
        test.assertTrue(header.startswith("data:image/"), header)
        test.assertIn(";base64", header)
        test.assertGreater(len(base64.b64decode(encoded, validate=True)), 0)


def _assert_image_usage_and_cost(
    test: unittest.TestCase, response: dict, model: str
) -> None:
    usage = cast(dict[str, Any], response.get("usage"))
    test.assertIsInstance(usage, dict, response)
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        test.assertIn(field, usage, response)

    cfg = get_model_config(model)
    if cfg.image_output:
        test.assertGreater(usage["prompt_tokens"], 0)
        test.assertGreater(usage["completion_tokens"], 0)
        test.assertGreaterEqual(
            usage["total_tokens"],
            usage["prompt_tokens"] + usage["completion_tokens"],
        )
        _assert_positive_cost(test, response)
        return

    test.assertTrue(cfg.image_generation)
    test.assertEqual(
        usage, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )
    cost = _assert_positive_cost(test, response)
    test.assertIsNotNone(cfg.per_image_price_usd)
    test.assertEqual(Decimal(cost["cost_usd"]), cfg.per_image_price_usd)


def _stream_events(response) -> list[dict]:
    payloads: list[str] = []
    for chunk in response.response:
        text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            if payload:
                payloads.append(payload)

    if payloads and payloads[-1] != "[DONE]":
        try:
            error_event = json.loads(payloads[-1])
        except (TypeError, ValueError):
            error_event = None
        if isinstance(error_event, dict) and error_event.get("error"):
            exception_type = error_event.get("exception_type", "ProviderError")
            raise AssertionError(
                f"Streaming provider error ({exception_type}): {error_event['error']}"
            )
    if not payloads or payloads[-1] != "[DONE]":
        raise AssertionError("Streaming response must end with [DONE]")
    if "[DONE]" in payloads[:-1]:
        raise AssertionError("Streaming response emitted [DONE] before the end")
    return [json.loads(payload) for payload in payloads[:-1]]


class TestLiveProviderUsageBilling(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        set_provider_config(
            ProviderConfig(
                openai_api_key=os.getenv("OPENAI_API_KEY") or None,
                anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
                google_api_key=os.getenv("GOOGLE_API_KEY") or None,
                xai_api_key=os.getenv("XAI_API_KEY") or None,
                bytedance_api_key=os.getenv("ARK_API_KEY") or None,
                openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
                zai_api_key=os.getenv("ZAI_API_KEY") or None,
                abliteration_api_key=os.getenv("ABLITERATION_API_KEY") or None,
                wavespeed_api_key=os.getenv("WAVESPEED_API_KEY") or None,
            )
        )
        set_price_feed(_FixedPriceFeed())  # type: ignore[arg-type]

    def setUp(self) -> None:
        self.tee_keys = MagicMock()
        self.tee_keys.sign_data.return_value = "integration-test-signature"
        self.tee_keys.get_tee_id.return_value = "00" * 32

    def test_non_streaming_usage_and_cost_for_chat_models(self) -> None:
        cases = [c for c in CHAT_MODELS if _has_key(c.secret_name)]
        if not cases:
            self.skipTest("No chat provider API keys configured")
        for case in cases:
            with self.subTest(provider=case.provider, model=case.model):
                with patch.object(
                    chat_controller,
                    "get_tee_keys",
                    return_value=self.tee_keys,
                ):
                    response = chat_controller._create_non_streaming_response(
                        _chat_request(model=case.model, stream=False)
                    )

                self.assertIsInstance(response, dict, response)
                self.assertNotIn("error", response)
                self.assertTrue(response["choices"][0]["message"]["content"])
                _assert_usage_and_cost(self, response, case.model)
                _assert_cost_headers(self, response)

    def test_streaming_usage_and_cost_for_chat_models(self) -> None:
        cases = [c for c in CHAT_MODELS if _has_key(c.secret_name)]
        if not cases:
            self.skipTest("No chat provider API keys configured")
        for case in cases:
            with self.subTest(provider=case.provider, model=case.model):
                with patch.object(
                    chat_controller,
                    "get_tee_keys",
                    return_value=self.tee_keys,
                ):
                    response = chat_controller._create_streaming_response(
                        _chat_request(model=case.model, stream=True)
                    )
                    events = _stream_events(response)

                self.assertGreaterEqual(len(events), 2, events)
                content_events = [
                    event
                    for event in events[:-1]
                    if event.get("choices", [{}])[0].get("delta", {}).get("content")
                ]
                self.assertTrue(content_events, events)
                for event in events[:-1]:
                    self.assertNotIn("usage", event)
                    self.assertNotIn("opengradient", event)

                final = events[-1]
                self.assertNotIn("error", final)
                self.assertIn("tee_signature", final)
                self.assertIsNotNone(final["choices"][0]["finish_reason"])
                _assert_usage_and_cost(self, final, case.model)

                billing_frame = ohttp_controller._build_billing_frame(final)
                self.assertTrue(
                    billing_frame.startswith(ohttp_controller.OHTTP_BILLING_FRAME_MAGIC)
                )

    def test_non_streaming_image_models_return_images_and_cost(self) -> None:
        cases = [c for c in IMAGE_MODELS if _has_key(c.secret_name)]
        if not cases:
            self.skipTest("No image provider API keys configured")
        for case in cases:
            with self.subTest(provider=case.provider, model=case.model):
                with (
                    patch.object(
                        chat_controller,
                        "get_tee_keys",
                        return_value=self.tee_keys,
                    ),
                    patch.object(
                        image_generation,
                        "get_tee_keys",
                        return_value=self.tee_keys,
                    ),
                ):
                    response = chat_controller._create_non_streaming_response(
                        _image_request(model=case.model, stream=False)
                    )

                self.assertIsInstance(response, dict, response)
                self.assertNotIn("error", response)
                _assert_images(self, response["choices"][0]["message"].get("images"))
                _assert_image_usage_and_cost(self, response, case.model)
                _assert_cost_headers(self, response)

    def test_streaming_image_models_return_images_and_billing_frame(self) -> None:
        cases = [c for c in IMAGE_MODELS if _has_key(c.secret_name)]
        if not cases:
            self.skipTest("No image provider API keys configured")
        for case in cases:
            with self.subTest(provider=case.provider, model=case.model):
                with (
                    patch.object(
                        chat_controller,
                        "get_tee_keys",
                        return_value=self.tee_keys,
                    ),
                    patch.object(
                        image_generation,
                        "get_tee_keys",
                        return_value=self.tee_keys,
                    ),
                ):
                    response = chat_controller._create_streaming_response(
                        _image_request(model=case.model, stream=True)
                    )
                    events = _stream_events(response)

                self.assertGreaterEqual(len(events), 1, events)
                for event in events[:-1]:
                    self.assertNotIn("usage", event)
                    self.assertNotIn("opengradient", event)
                    self.assertNotIn("images", event)

                final = events[-1]
                self.assertNotIn("error", final)
                self.assertIn("tee_signature", final)
                self.assertIsNotNone(final["choices"][0]["finish_reason"])
                _assert_images(self, final.get("images"))
                _assert_image_usage_and_cost(self, final, case.model)

                billing_frame = ohttp_controller._build_billing_frame(final)
                self.assertTrue(
                    billing_frame.startswith(ohttp_controller.OHTTP_BILLING_FRAME_MAGIC)
                )

    def test_provider_reported_usd_cost_non_streaming_and_streaming(self) -> None:
        """Verify OpenRouter (usage.cost) and xAI (cost_in_usd_ticks) populate
        usage['provider_cost_usd'] on both non-streaming and streaming calls,
        that compute_session_cost bills that exact figure, and that its units
        match the local registry within a tight sanity band on pinned models."""
        all_cases = (
            ("x-ai", "grok-4.3", "XAI_API_KEY", True),
            ("openrouter", "deepseek-v4-pro", "OPENROUTER_API_KEY", True),
            ("openrouter", "hy3", "OPENROUTER_API_KEY", False),
        )
        cases = [c for c in all_cases if _has_key(c[2])]
        if not cases:
            self.skipTest("Neither XAI_API_KEY nor OPENROUTER_API_KEY is configured")
        messages = [{"role": "user", "content": "Reply with exactly: OK"}]
        for provider, model, _secret, check_registry_ratio in cases:
            for stream in (False, True):
                with self.subTest(provider=provider, model=model, stream=stream):
                    if stream:
                        usage: dict[str, Any] | None = None
                        for chunk in stream_chat(
                            messages,
                            model=model,
                            temperature=0.0,
                            max_tokens=128,
                            enable_prompt_cache=False,
                        ):
                            if chunk.usage is not None:
                                usage = chunk.usage
                    else:
                        result = invoke_chat(
                            messages,
                            model=model,
                            temperature=0.0,
                            max_tokens=128,
                            enable_prompt_cache=False,
                        )
                        usage = result.usage

                    self.assertIsNotNone(usage, f"Missing usage for {model}")
                    assert usage is not None
                    provider_usd = usage.get("provider_cost_usd")
                    self.assertIsInstance(
                        provider_usd,
                        Decimal,
                        f"{provider}/{model} (stream={stream}) did not report provider_cost_usd: {usage}",
                    )
                    assert isinstance(provider_usd, Decimal)
                    self.assertGreater(provider_usd, Decimal(0))

                    # compute_session_cost must bill the exact provider USD
                    # (up to 1 wei OPG ROUND_CEILING).
                    settled = compute_session_cost(model, usage)
                    self.assertIsNotNone(settled)
                    assert settled is not None
                    self.assertGreaterEqual(settled.cost_usd, provider_usd)
                    self.assertLess(
                        settled.cost_usd - provider_usd,
                        Decimal("0.000000000001"),
                    )

                    # Catch any unit/scaling bug (e.g. ticks off by 10x) by
                    # comparing against the local registry estimate on pinned
                    # models.
                    if check_registry_ratio:
                        without_provider_cost = {
                            k: v for k, v in usage.items() if k != "provider_cost_usd"
                        }
                        registry_est = compute_session_cost(
                            model, without_provider_cost
                        )
                        self.assertIsNotNone(registry_est)
                        assert registry_est is not None
                        ratio = provider_usd / registry_est.cost_usd
                        self.assertGreaterEqual(
                            ratio,
                            Decimal("0.25"),
                            f"provider_cost_usd={provider_usd} vs registry={registry_est.cost_usd} ({usage})",
                        )
                        self.assertLessEqual(
                            ratio,
                            Decimal("4.0"),
                            f"provider_cost_usd={provider_usd} vs registry={registry_est.cost_usd} ({usage})",
                        )

    def test_prompt_caching_hits_and_reduces_cost(self) -> None:
        """Two consecutive turns with a shared >2,000-token prefix must hit the
        prompt cache on turn 2 and bill strictly less than uncached token math
        on both Anthropic (5m automatic cache) and xAI (conversation_cache_key
        + cost_in_usd_ticks)."""
        all_cache_cases = (
            ("anthropic", "claude-sonnet-4-5", "ANTHROPIC_API_KEY"),
            ("x-ai", "grok-4.3", "XAI_API_KEY"),
        )
        cache_cases = [c for c in all_cache_cases if _has_key(c[2])]
        if not cache_cases:
            self.skipTest("Neither ANTHROPIC_API_KEY nor XAI_API_KEY is configured")
        nonce = uuid.uuid4().hex
        # ~2,200 tokens of deterministic text — safely above Anthropic Sonnet
        # 4.5's 1,024-token minimum and xAI's prefix cache minimum.
        shared_prefix = (
            f"Reference dossier nonce {nonce}. Keep replies to one word.\n"
            + "\n".join(
                f"Entry {i:03d}: Synthetic calibration record {nonce}-{i} "
                f"documenting deterministic enclave benchmark parameter alpha-{i}."
                for i in range(160)
            )
        )

        for provider, model, _secret in cache_cases:
            with self.subTest(provider=provider, model=model):
                turn1_messages: list[Any] = [
                    ChatCompletionRequestSystemMessage(
                        role="system", content=shared_prefix
                    ),
                    ChatCompletionRequestUserMessage(
                        role="user", content="Reply with the single word: ALPHA"
                    ),
                ]
                turn1_req = CreateChatCompletionRequest(
                    model=model,
                    messages=turn1_messages,
                    max_tokens=64,
                    temperature=0,
                    stream=False,
                )
                with patch.object(
                    chat_controller, "get_tee_keys", return_value=self.tee_keys
                ):
                    turn1 = chat_controller._create_non_streaming_response(turn1_req)

                self.assertIsInstance(turn1, dict, turn1)
                self.assertNotIn("error", turn1)
                _assert_usage_and_cost(self, turn1, model)
                turn1_reply = turn1["choices"][0]["message"]["content"]
                self.assertTrue(turn1_reply)
                if provider == "anthropic":
                    t1_details = turn1["usage"].get("prompt_tokens_details") or {}
                    self.assertGreater(
                        int(t1_details.get("cache_write_tokens") or 0),
                        0,
                        f"Expected Anthropic turn 1 cache write: {turn1['usage']}",
                    )

                time.sleep(0.5)

                turn2_messages: list[Any] = [
                    *turn1_messages,
                    ChatCompletionRequestAssistantMessage(
                        role="assistant", content=turn1_reply
                    ),
                    ChatCompletionRequestUserMessage(
                        role="user", content="Reply with the single word: BETA"
                    ),
                ]
                turn2_req = CreateChatCompletionRequest(
                    model=model,
                    messages=turn2_messages,
                    max_tokens=64,
                    temperature=0,
                    stream=False,
                )
                with patch.object(
                    chat_controller, "get_tee_keys", return_value=self.tee_keys
                ):
                    turn2 = chat_controller._create_non_streaming_response(turn2_req)

                self.assertIsInstance(turn2, dict, turn2)
                self.assertNotIn("error", turn2)
                _assert_usage_and_cost(self, turn2, model)

                t2_usage = turn2["usage"]
                t2_details = t2_usage.get("prompt_tokens_details") or {}
                cached_tokens = int(t2_details.get("cached_tokens") or 0)
                self.assertGreater(
                    cached_tokens,
                    0,
                    f"Expected {provider} turn 2 cache hit: {t2_usage}",
                )

                # Turn 2's billed USD must be strictly lower than full uncached
                # input+output pricing, proving the cache discount flows all the
                # way into opengradient.cost_usd.
                cfg = get_model_config(model)
                uncached_usd = (
                    Decimal(t2_usage["prompt_tokens"]) * cfg.input_price_usd
                    + Decimal(t2_usage["completion_tokens"]) * cfg.output_price_usd
                )
                settled_usd = Decimal(turn2["opengradient"]["cost_usd"])
                self.assertLess(
                    settled_usd,
                    uncached_usd,
                    f"Expected cached cost {settled_usd} < uncached {uncached_usd} ({t2_usage})",
                )


if __name__ == "__main__":
    unittest.main()
