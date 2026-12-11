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
import struct
import time
import unittest
import uuid
import zlib
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, cast
from unittest.mock import MagicMock, patch

from tee_gateway import image_generation
from tee_gateway.config import ProviderConfig
from tee_gateway.controllers import (
    chat_controller,
    completions_controller,
    ohttp_controller,
)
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
    _ProviderCase("OpenAI", "gpt-6-luna", "OPENAI_API_KEY"),
    _ProviderCase("Anthropic", "claude-haiku-4-5", "ANTHROPIC_API_KEY"),
    _ProviderCase("Google", "gemini-3.5-flash-lite", "GOOGLE_API_KEY"),
    _ProviderCase("xAI", "grok-4.3", "XAI_API_KEY"),
    _ProviderCase("ByteDance", "deepseek-v4-flash", "ARK_API_KEY"),
    _ProviderCase("OpenRouter", "hy4-flash", "OPENROUTER_API_KEY"),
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
    _ProviderCase("OpenRouter", "hy4-flash", "OPENROUTER_API_KEY"),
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


def _solid_red_png_data_uri(width: int = 64, height: int = 64) -> str:
    """Build a valid solid-red RGB PNG as a base64 data URI using stdlib only."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + (b"\xff\x00\x00" * width) for _ in range(height))
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw_rows))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _minimal_pdf_data_uri(text: str) -> str:
    """Build a minimal valid single-page PDF 1.4 containing *text*."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 18 Tf 72 720 Td ({escaped}) Tj ET\n".encode("ascii")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
        + stream
        + b"endstream\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return "data:application/pdf;base64," + base64.b64encode(bytes(out)).decode("ascii")


def _assert_images(test: unittest.TestCase, images: Any) -> None:
    test.assertIsInstance(images, list)
    test.assertGreater(len(images), 0, images)
    for image in images:
        test.assertIsInstance(image, str)
        header, separator, encoded = image.partition(",")
        test.assertTrue(separator, image[:100])
        test.assertTrue(header.startswith("data:image/"), header)
        test.assertIn(";base64", header)
        raw = base64.b64decode(encoded, validate=True)
        test.assertGreaterEqual(len(raw), 1024, f"Image too small ({len(raw)} bytes)")
        is_png = raw.startswith(b"\x89PNG\r\n\x1a\n")
        is_jpeg = raw.startswith(b"\xff\xd8\xff")
        is_webp = raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
        test.assertTrue(
            is_png or is_jpeg or is_webp,
            f"Decoded image lacks PNG/JPEG/WebP magic bytes: {raw[:16]!r}",
        )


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


def _collect_stream_text(events: list[dict]) -> str:
    return "".join(
        event.get("choices", [{}])[0].get("delta", {}).get("content", "")
        for event in events[:-1]
    )


def _collect_stream_tool_calls(events: list[dict]) -> list[dict[str, Any]]:
    assembled: dict[int, dict[str, Any]] = {}
    for event in events[:-1]:
        delta = event.get("choices", [{}])[0].get("delta", {})
        for tc in delta.get("tool_calls") or []:
            idx = int(tc.get("index", 0))
            entry = assembled.setdefault(
                idx,
                {
                    "id": "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            if tc.get("id"):
                entry["id"] = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                entry["function"]["name"] = fn["name"]
            if fn.get("arguments"):
                entry["function"]["arguments"] += fn["arguments"]
    return [assembled[i] for i in sorted(assembled)]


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
                content = response["choices"][0]["message"]["content"]
                self.assertIsInstance(content, str)
                self.assertIn("ok", content.lower(), response)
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
                streamed_text = _collect_stream_text(events)
                self.assertIn("ok", streamed_text.lower(), events)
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
            ("openrouter", "ergo-1.0", "OPENROUTER_API_KEY", True),
            ("openrouter", "hy4-flash", "OPENROUTER_API_KEY", False),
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

    def _build_cacheable_prefix(self) -> str:
        """Build a fresh ~3,200-token deterministic prefix safely above
        Anthropic (2,048), OpenAI (1,024), xAI, and Gemini implicit caching
        minimum thresholds."""
        nonce = uuid.uuid4().hex
        return (
            f"Reference dossier nonce {nonce}. Keep replies to one word.\n"
            + "\n".join(
                f"Entry {i:03d}: Synthetic calibration record {nonce}-{i} "
                f"documenting deterministic enclave benchmark parameter alpha-{i}."
                for i in range(240)
            )
        )

    def _run_chat_turn(
        self, req: CreateChatCompletionRequest, *, stream: bool
    ) -> tuple[dict[str, Any], str]:
        with patch.object(chat_controller, "get_tee_keys", return_value=self.tee_keys):
            if stream:
                resp = chat_controller._create_streaming_response(req)
                events = _stream_events(resp)
                return events[-1], _collect_stream_text(events)
            result = chat_controller._create_non_streaming_response(req)
            self.assertIsInstance(result, dict, result)
            return result, result["choices"][0]["message"]["content"]

    def test_prompt_caching_hits_and_reduces_cost(self) -> None:
        """Two consecutive turns with a shared >2,000-token prefix must hit the
        prompt cache on turn 2 and bill strictly less than uncached token math
        on both Anthropic (5m automatic cache) and xAI (conversation_cache_key
        + cost_in_usd_ticks), in both non-streaming and streaming modes."""
        all_cache_cases = (
            ("anthropic", "claude-sonnet-5-5", "ANTHROPIC_API_KEY"),
            ("x-ai", "grok-4.3", "XAI_API_KEY"),
        )
        cache_cases = [c for c in all_cache_cases if _has_key(c[2])]
        if not cache_cases:
            self.skipTest("Neither ANTHROPIC_API_KEY nor XAI_API_KEY is configured")

        for provider, model, _secret in cache_cases:
            for stream in (False, True):
                with self.subTest(provider=provider, model=model, stream=stream):
                    # Fresh prefix per (provider, stream) so turn 1 always tests
                    # a real cache write rather than hitting the prior mode's cache.
                    shared_prefix = self._build_cacheable_prefix()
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
                        max_tokens=128,
                        temperature=0,
                        stream=stream,
                    )
                    turn1, turn1_reply = self._run_chat_turn(turn1_req, stream=stream)

                    self.assertNotIn("error", turn1)
                    _assert_usage_and_cost(self, turn1, model)
                    self.assertTrue(turn1_reply)
                    if provider == "anthropic":
                        t1_details = turn1["usage"].get("prompt_tokens_details") or {}
                        self.assertGreater(
                            int(t1_details.get("cache_write_tokens") or 0),
                            0,
                            f"Expected Anthropic turn 1 (stream={stream}) cache write: {turn1['usage']}",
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
                        max_tokens=128,
                        temperature=0,
                        stream=stream,
                    )
                    turn2, turn2_reply = self._run_chat_turn(turn2_req, stream=stream)

                    self.assertNotIn("error", turn2)
                    self.assertTrue(turn2_reply)
                    _assert_usage_and_cost(self, turn2, model)

                    t2_usage = turn2["usage"]
                    t2_details = t2_usage.get("prompt_tokens_details") or {}
                    cached_tokens = int(t2_details.get("cached_tokens") or 0)
                    self.assertGreater(
                        cached_tokens,
                        0,
                        f"Expected {provider} (stream={stream}) turn 2 cache hit: {t2_usage}",
                    )

                    # Turn 2's billed USD must be strictly lower than full uncached
                    # input+output pricing, proving the cache discount flows all the
                    # way into opengradient.cost_usd and OHTTP billing projection.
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

                    if stream:
                        billing_frame = ohttp_controller._build_billing_frame(turn2)
                        magic = ohttp_controller.OHTTP_BILLING_FRAME_MAGIC
                        self.assertTrue(billing_frame.startswith(magic))
                        frame_len = int.from_bytes(
                            billing_frame[len(magic) : len(magic) + 4], "big"
                        )
                        frame_payload = json.loads(
                            billing_frame[
                                len(magic) + 4 : len(magic) + 4 + frame_len
                            ].decode("utf-8")
                        )
                        self.assertEqual(
                            frame_payload["cost_usd"],
                            turn2["opengradient"]["cost_usd"],
                        )
                    else:
                        _assert_cost_headers(self, turn2)

    def test_prompt_cache_read_reporting_openai_and_google(self) -> None:
        """Verify OpenAI (prompt_tokens_details.cached_tokens) and Google Gemini
        (cached_content_token_count) report positive cached_tokens on repeated
        >2,000-token prefixes in both non-streaming and streaming modes."""
        all_cases = (
            ("openai", "gpt-6-luna", "OPENAI_API_KEY"),
            ("google", "gemini-3.5-flash-lite", "GOOGLE_API_KEY"),
        )
        cases = [c for c in all_cases if _has_key(c[2])]
        if not cases:
            self.skipTest("Neither OPENAI_API_KEY nor GOOGLE_API_KEY is configured")

        for provider, model, _secret in cases:
            for stream in (False, True):
                with self.subTest(provider=provider, model=model, stream=stream):
                    shared_prefix = self._build_cacheable_prefix()
                    history: list[Any] = [
                        ChatCompletionRequestSystemMessage(
                            role="system", content=shared_prefix
                        ),
                        ChatCompletionRequestUserMessage(
                            role="user", content="Reply with the single word: ALPHA"
                        ),
                    ]
                    t1_req = CreateChatCompletionRequest(
                        model=model,
                        messages=list(history),
                        max_tokens=512,
                        temperature=0,
                        stream=stream,
                    )
                    t1, t1_reply = self._run_chat_turn(t1_req, stream=stream)
                    self.assertNotIn("error", t1)
                    self.assertTrue(t1_reply)
                    _assert_usage_and_cost(self, t1, model)

                    history.append(
                        ChatCompletionRequestAssistantMessage(
                            role="assistant", content=t1_reply
                        )
                    )

                    # Implicit prefix caches on OpenAI/Gemini can occasionally
                    # miss on the very first follow-up while propagating; allow
                    # one extra turn with the same prefix before failing.
                    cached_tokens = 0
                    last_usage: dict[str, Any] = {}
                    for word in ("BETA", "GAMMA"):
                        time.sleep(1.0)
                        history.append(
                            ChatCompletionRequestUserMessage(
                                role="user",
                                content=f"Reply with the single word: {word}",
                            )
                        )
                        req = CreateChatCompletionRequest(
                            model=model,
                            messages=list(history),
                            max_tokens=512,
                            temperature=0,
                            stream=stream,
                        )
                        resp, reply = self._run_chat_turn(req, stream=stream)
                        self.assertNotIn("error", resp)
                        self.assertTrue(reply)
                        _assert_usage_and_cost(self, resp, model)
                        last_usage = resp["usage"]
                        details = last_usage.get("prompt_tokens_details") or {}
                        cached_tokens = int(details.get("cached_tokens") or 0)
                        if cached_tokens > 0:
                            break
                        history.append(
                            ChatCompletionRequestAssistantMessage(
                                role="assistant", content=reply
                            )
                        )

                    self.assertGreater(
                        cached_tokens,
                        0,
                        f"Expected {provider}/{model} (stream={stream}) cached_tokens > 0: {last_usage}",
                    )

    def test_vision_image_input_understanding(self) -> None:
        """Send a generated solid-red PNG via image_url and verify each vision
        provider actually decodes and identifies the image content in both
        non-streaming and streaming modes."""
        all_cases = (
            ("OpenAI", "gpt-6-luna", "OPENAI_API_KEY"),
            ("Anthropic", "claude-sonnet-5-5", "ANTHROPIC_API_KEY"),
            ("xAI", "grok-4.3", "XAI_API_KEY"),
            ("Google", "gemini-3.5-flash-lite", "GOOGLE_API_KEY"),
        )
        cases = [c for c in all_cases if _has_key(c[2])]
        if not cases:
            self.skipTest("No vision provider API keys configured")

        red_png = _solid_red_png_data_uri()
        for provider, model, _secret in cases:
            for stream in (False, True):
                with self.subTest(provider=provider, model=model, stream=stream):
                    req = chat_controller._parse_chat_request(
                        {
                            "model": model,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": (
                                                "What single primary color fills "
                                                "this image? Reply with one word."
                                            ),
                                        },
                                        {
                                            "type": "image_url",
                                            "image_url": {"url": red_png},
                                        },
                                    ],
                                }
                            ],
                            "max_tokens": 512,
                            "temperature": 0,
                            "stream": stream,
                        }
                    )
                    with patch.object(
                        chat_controller, "get_tee_keys", return_value=self.tee_keys
                    ):
                        if stream:
                            resp = chat_controller._create_streaming_response(req)
                            events = _stream_events(resp)
                            reply = _collect_stream_text(events)
                            final = events[-1]
                        else:
                            final = chat_controller._create_non_streaming_response(req)
                            self.assertIsInstance(final, dict, final)
                            reply = final["choices"][0]["message"]["content"]

                    self.assertNotIn("error", final)
                    self.assertIn(
                        "red",
                        reply.lower(),
                        f"{provider}/{model} (stream={stream}) failed vision check: {reply!r}",
                    )
                    _assert_usage_and_cost(self, final, model)

    def test_pdf_document_input_understanding(self) -> None:
        """Send a generated PDF via OpenAI file_data attachment and verify each
        PDF-capable provider extracts the embedded secret code."""
        all_cases = (
            ("OpenAI", "gpt-6-luna", "OPENAI_API_KEY"),
            ("Anthropic", "claude-sonnet-5-5", "ANTHROPIC_API_KEY"),
            ("Google", "gemini-3.5-flash-lite", "GOOGLE_API_KEY"),
        )
        cases = [c for c in all_cases if _has_key(c[2])]
        if not cases:
            self.skipTest("No PDF-capable provider API keys configured")

        pdf_uri = _minimal_pdf_data_uri("SECRET CODE: FLAMINGO-7742")
        for provider, model, _secret in cases:
            with self.subTest(provider=provider, model=model):
                req = chat_controller._parse_chat_request(
                    {
                        "model": model,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "file",
                                        "file": {
                                            "filename": "secret.pdf",
                                            "file_data": pdf_uri,
                                        },
                                    },
                                    {
                                        "type": "text",
                                        "text": (
                                            "Read the attached PDF and reply "
                                            "with ONLY the exact secret code "
                                            "shown inside it."
                                        ),
                                    },
                                ],
                            }
                        ],
                        "max_tokens": 512,
                        "temperature": 0,
                        "stream": False,
                    }
                )
                with patch.object(
                    chat_controller, "get_tee_keys", return_value=self.tee_keys
                ):
                    response = chat_controller._create_non_streaming_response(req)

                self.assertIsInstance(response, dict, response)
                self.assertNotIn("error", response)
                reply = response["choices"][0]["message"]["content"]
                self.assertIn(
                    "flamingo-7742",
                    reply.lower(),
                    f"{provider}/{model} failed PDF check: {reply!r}",
                )
                _assert_usage_and_cost(self, response, model)

    def test_tool_calling_round_trip_non_streaming_and_streaming(self) -> None:
        """Verify two-turn tool calling (tool_calls emission -> role='tool'
        result -> final answer) across OpenAI Chat Completions, OpenAI
        Responses API, Anthropic, xAI, and Google in both streaming and
        non-streaming modes."""
        all_cases = (
            ("OpenAI-Chat", "gpt-4.1-mini", "OPENAI_API_KEY"),
            ("OpenAI-Responses", "gpt-6-luna", "OPENAI_API_KEY"),
            ("Anthropic", "claude-haiku-4-5", "ANTHROPIC_API_KEY"),
            ("xAI", "grok-4.3", "XAI_API_KEY"),
            ("Google", "gemini-3.5-flash-lite", "GOOGLE_API_KEY"),
        )
        cases = [c for c in all_cases if _has_key(c[2])]
        if not cases:
            self.skipTest("No tool-calling provider API keys configured")

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_secret_temperature",
                    "description": (
                        "Look up the current synthetic sensor temperature "
                        "for a given city."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name, e.g. Tokyo",
                            }
                        },
                        "required": ["city"],
                    },
                },
            }
        ]
        user_msg = {
            "role": "user",
            "content": (
                "You MUST call the get_secret_temperature tool for Tokyo "
                "before answering. Once you receive the sensor reading, "
                "state the temperature number."
            ),
        }

        for provider, model, _secret in cases:
            for stream in (False, True):
                with self.subTest(provider=provider, model=model, stream=stream):
                    t1_req = chat_controller._parse_chat_request(
                        {
                            "model": model,
                            "messages": [user_msg],
                            "tools": tools,
                            "max_tokens": 512,
                            "temperature": 0,
                            "stream": stream,
                        }
                    )
                    with patch.object(
                        chat_controller, "get_tee_keys", return_value=self.tee_keys
                    ):
                        if stream:
                            t1_resp = chat_controller._create_streaming_response(t1_req)
                            t1_events = _stream_events(t1_resp)
                            t1_final = t1_events[-1]
                            t1_finish = t1_final["choices"][0]["finish_reason"]
                            tool_calls = _collect_stream_tool_calls(t1_events)
                        else:
                            t1_final = chat_controller._create_non_streaming_response(
                                t1_req
                            )
                            self.assertIsInstance(t1_final, dict, t1_final)
                            t1_finish = t1_final["choices"][0]["finish_reason"]
                            tool_calls = (
                                t1_final["choices"][0]["message"].get("tool_calls")
                                or []
                            )

                    self.assertNotIn("error", t1_final)
                    self.assertEqual(
                        t1_finish,
                        "tool_calls",
                        f"{provider}/{model} (stream={stream}) turn 1 finish_reason: {t1_final}",
                    )
                    self.assertTrue(
                        tool_calls,
                        f"{provider}/{model} (stream={stream}) emitted no tool_calls",
                    )
                    tc = tool_calls[0]
                    self.assertTrue(tc.get("id"), tc)
                    self.assertEqual(
                        tc["function"]["name"], "get_secret_temperature", tc
                    )
                    parsed_args = json.loads(tc["function"]["arguments"])
                    self.assertIn(
                        "tokyo", str(parsed_args.get("city", "")).lower(), parsed_args
                    )
                    _assert_usage_and_cost(self, t1_final, model)

                    # Turn 2: feed the assistant tool_call and tool result back
                    # through the gateway to verify full multi-turn conversion.
                    t2_req = chat_controller._parse_chat_request(
                        {
                            "model": model,
                            "messages": [
                                user_msg,
                                {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [tc],
                                },
                                {
                                    "role": "tool",
                                    "tool_call_id": tc["id"],
                                    "content": json.dumps(
                                        {
                                            "temperature_c": 42,
                                            "condition": "neon-rain",
                                        }
                                    ),
                                },
                            ],
                            "tools": tools,
                            "max_tokens": 512,
                            "temperature": 0,
                            "stream": stream,
                        }
                    )
                    with patch.object(
                        chat_controller, "get_tee_keys", return_value=self.tee_keys
                    ):
                        if stream:
                            t2_resp = chat_controller._create_streaming_response(t2_req)
                            t2_events = _stream_events(t2_resp)
                            t2_final = t2_events[-1]
                            t2_reply = _collect_stream_text(t2_events)
                        else:
                            t2_final = chat_controller._create_non_streaming_response(
                                t2_req
                            )
                            self.assertIsInstance(t2_final, dict, t2_final)
                            t2_reply = t2_final["choices"][0]["message"]["content"]

                    self.assertNotIn("error", t2_final)
                    self.assertIn(
                        "42",
                        t2_reply,
                        f"{provider}/{model} (stream={stream}) turn 2 reply missing 42: {t2_reply!r}",
                    )
                    _assert_usage_and_cost(self, t2_final, model)

    def test_structured_outputs_json_schema_non_streaming_and_streaming(self) -> None:
        """Verify strict json_schema structured outputs (including Anthropic's
        native output_config path) return valid JSON matching the schema in
        both non-streaming and streaming modes."""
        all_cases = (
            ("OpenAI", "gpt-6-luna", "OPENAI_API_KEY"),
            ("Anthropic", "claude-sonnet-5-5", "ANTHROPIC_API_KEY"),
            ("xAI", "grok-4.3", "XAI_API_KEY"),
            ("Google", "gemini-3.5-flash-lite", "GOOGLE_API_KEY"),
        )
        cases = [c for c in all_cases if _has_key(c[2])]
        if not cases:
            self.skipTest("No structured-output provider API keys configured")

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "capital_info",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "country": {"type": "string"},
                        "population_millions": {"type": "integer"},
                    },
                    "required": ["city", "country", "population_millions"],
                    "additionalProperties": False,
                },
            },
        }

        for provider, model, _secret in cases:
            for stream in (False, True):
                with self.subTest(provider=provider, model=model, stream=stream):
                    req = chat_controller._parse_chat_request(
                        {
                            "model": model,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": (
                                        "Return the capital of France with an "
                                        "approximate integer population in millions."
                                    ),
                                }
                            ],
                            "response_format": response_format,
                            "max_tokens": 512,
                            "temperature": 0,
                            "stream": stream,
                        }
                    )
                    with patch.object(
                        chat_controller, "get_tee_keys", return_value=self.tee_keys
                    ):
                        if stream:
                            resp = chat_controller._create_streaming_response(req)
                            events = _stream_events(resp)
                            final = events[-1]
                            raw_text = _collect_stream_text(events)
                        else:
                            final = chat_controller._create_non_streaming_response(req)
                            self.assertIsInstance(final, dict, final)
                            raw_text = final["choices"][0]["message"]["content"]

                    self.assertNotIn("error", final)
                    parsed = json.loads(raw_text)
                    self.assertIsInstance(parsed, dict, parsed)
                    self.assertIn("paris", str(parsed.get("city", "")).lower(), parsed)
                    self.assertIn(
                        "france", str(parsed.get("country", "")).lower(), parsed
                    )
                    self.assertIsInstance(
                        parsed.get("population_millions"), int, parsed
                    )
                    self.assertFalse(
                        isinstance(parsed.get("population_millions"), bool)
                    )
                    _assert_usage_and_cost(self, final, model)

    def test_image_edit_with_reference_image(self) -> None:
        """Verify image-to-image editing with a reference PNG routes through
        OpenAI's multipart /images/edits endpoint and returns valid image bytes
        plus expected flat per-image billing."""
        if not _has_key("OPENAI_API_KEY"):
            self.skipTest("OPENAI_API_KEY not configured")

        red_png = _solid_red_png_data_uri()
        req = chat_controller._parse_chat_request(
            {
                "model": "gpt-image-2",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Add a bright white star in the center of this red square.",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": red_png},
                            },
                        ],
                    }
                ],
                "max_tokens": 4096,
                "temperature": 0,
                "stream": False,
            }
        )
        with (
            patch.object(chat_controller, "get_tee_keys", return_value=self.tee_keys),
            patch.object(image_generation, "get_tee_keys", return_value=self.tee_keys),
        ):
            response = chat_controller._create_non_streaming_response(req)

        self.assertIsInstance(response, dict, response)
        self.assertNotIn("error", response)
        _assert_images(self, response["choices"][0]["message"].get("images"))
        _assert_image_usage_and_cost(self, response, "gpt-image-2")
        _assert_cost_headers(self, response)

    def test_legacy_completions_endpoint_and_no_anthropic_cache_write(self) -> None:
        """Verify /v1/completions returns valid completion text, TEE fields,
        and billing across providers, and never writes to Anthropic's prompt
        cache even when the prompt exceeds Anthropic's cacheable threshold."""
        all_cases = (
            ("OpenAI", "gpt-6-luna", "OPENAI_API_KEY"),
            ("Anthropic", "claude-sonnet-5-5", "ANTHROPIC_API_KEY"),
            ("xAI", "grok-4.3", "XAI_API_KEY"),
        )
        cases = [c for c in all_cases if _has_key(c[2])]
        if not cases:
            self.skipTest("No provider API keys configured for /v1/completions")

        nonce = uuid.uuid4().hex
        long_prompt = (
            f"Reference calibration block {nonce}.\n"
            + "\n".join(
                f"Row {i:03d}: Synthetic benchmark entry {nonce}-{i} verifying "
                f"single-shot completions disable Anthropic prompt cache writes."
                for i in range(220)
            )
            + "\nReply with exactly: OK"
        )

        for provider, model, _secret in cases:
            with self.subTest(provider=provider, model=model):
                prompt = (
                    long_prompt if provider == "Anthropic" else "Reply with exactly: OK"
                )
                mock_connexion = MagicMock()
                mock_connexion.request.is_json = True
                mock_connexion.request.get_json.return_value = {
                    "model": model,
                    "prompt": prompt,
                    "max_tokens": 512,
                    "temperature": 0,
                }
                with (
                    patch.object(completions_controller, "connexion", mock_connexion),
                    patch.object(
                        completions_controller,
                        "get_tee_keys",
                        return_value=self.tee_keys,
                    ),
                ):
                    response = completions_controller.create_completion(None)

                self.assertIsInstance(response, dict, response)
                self.assertNotIn("error", response)
                self.assertEqual(response["object"], "text_completion")
                self.assertIn("tee_signature", response)
                text = response["choices"][0]["text"]
                self.assertIsInstance(text, str)
                self.assertIn("ok", text.lower(), response)
                _assert_usage_and_cost(self, response, model)
                if provider == "Anthropic":
                    details = response["usage"].get("prompt_tokens_details") or {}
                    self.assertEqual(
                        int(details.get("cache_write_tokens") or 0),
                        0,
                        f"/v1/completions should not trigger Anthropic cache writes: {response['usage']}",
                    )

    def test_xai_grok_reasoning_effort_low_non_streaming_and_streaming(self) -> None:
        """Exercise the exact production chat-app payload for grok-4.3 and
        grok-4.7 (reasoning_effort='low', temperature=0.7, prompt_cache_key)
        in both non-streaming and streaming modes over xai_http_client
        (HTTP/1.1), asserting valid reply text, usage, exact xAI cost, and
        OHTTP billing headers."""
        if not _has_key("XAI_API_KEY"):
            self.skipTest("XAI_API_KEY not configured")

        for model in ("grok-4.3", "grok-4.7"):
            for stream in (False, True):
                with self.subTest(model=model, stream=stream):
                    req = chat_controller._parse_chat_request(
                        {
                            "model": model,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": "What is 2 + 2? Reply with just the number.",
                                }
                            ],
                            "max_tokens": 512,
                            "temperature": 0.7,
                            "reasoning_effort": "low",
                            "stream": stream,
                        }
                    )
                    with patch.object(
                        chat_controller, "get_tee_keys", return_value=self.tee_keys
                    ):
                        if stream:
                            resp = chat_controller._create_streaming_response(req)
                            events = _stream_events(resp)
                            final = events[-1]
                            reply_text = _collect_stream_text(events)
                        else:
                            final = chat_controller._create_non_streaming_response(req)
                            self.assertIsInstance(final, dict, final)
                            reply_text = final["choices"][0]["message"]["content"]

                    self.assertNotIn("error", final)
                    self.assertIn(
                        "4",
                        reply_text,
                        f"{model} (stream={stream}) unexpected reply: {reply_text!r}",
                    )
                    _assert_usage_and_cost(self, final, model)
                    _assert_cost_headers(self, final)


if __name__ == "__main__":
    unittest.main()
