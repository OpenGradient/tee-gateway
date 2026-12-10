"""xAI non-streaming requests go to xAI as streams.

``openai_compat.invoke`` calls xAI with ``stream=True`` and gathers the
deltas, as LangChain's ``ChatXAI(streaming=True)`` did, rather than holding a
silent ``stream=False`` connection open while Grok reasons. These tests serve
an xAI-shaped SSE stream from a mock transport and check what was asked of
xAI and what the caller gets back, cost included.
"""

import json
import unittest
from decimal import Decimal
from typing import Any

import httpx

from tee_gateway.llm_backend import build_request_options
from tee_gateway.price_feed import set_price_feed
from tee_gateway.pricing import compute_session_cost
from tee_gateway.providers import openai_compat


class _FixedPriceFeed:
    def get_price(self) -> Decimal:
        return Decimal("0.05")


def _usage(completion: int, *, ticks: int | None = None) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "prompt_tokens": 7000,
        "completion_tokens": completion,
        "total_tokens": 7000 + completion,
        "prompt_tokens_details": {"text_tokens": 7000, "cached_tokens": 6144},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    if ticks is not None:
        usage["cost_in_usd_ticks"] = ticks
    return usage


def _chunk(delta: dict, *, finish: str | None = None, usage: dict | None = None):
    choice: dict[str, Any] = {"index": 0, "delta": delta}
    if finish:
        choice["finish_reason"] = finish
    chunk: dict[str, Any] = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "grok-4.3",
        "choices": [choice],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def _completion(chunks: list[dict]) -> dict[str, Any]:
    """The single response xAI returns for the same reply without streaming."""
    content = "".join(
        c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"]
    )
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "grok-4.3",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": chunks[-1].get("usage"),
    }


def _sse(chunks: list[dict]) -> bytes:
    events = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return (events + "data: [DONE]\n\n").encode()


class TestXaiInvokeStreams(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        set_price_feed(_FixedPriceFeed())  # type: ignore[arg-type]

    def _invoke(self, chunks: list[dict], **request: Any):
        sent: list[dict] = []

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            sent.append(body)
            if not body.get("stream"):
                # Answer a stream=False request the way xAI would, so a
                # regression fails on the stream assertion below rather than
                # on the SDK misreading an SSE body.
                return httpx.Response(200, json=_completion(chunks))
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse(chunks),
            )

        messages = [{"role": "user", "content": "Draw a cat."}]
        opts = build_request_options(
            model="grok-4.3",
            temperature=0.0,
            max_tokens=256,
            messages=messages,
            **request,
        )
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            result = openai_compat.invoke(
                messages,
                opts,
                api_key="test-key",
                base_url="https://api.x.ai/v1",
                http_client=client,
            )
        self.assertEqual(len(sent), 1)
        return sent[0], result

    def test_asks_xai_for_a_stream_and_returns_one_reply_with_its_cost(self):
        body, result = self._invoke(
            [
                _chunk({"role": "assistant", "content": "A cat"}, usage=_usage(2)),
                _chunk({"content": " on a mat."}, usage=_usage(5)),
                _chunk({}, finish="stop", usage=_usage(5, ticks=30_000_000)),
            ]
        )

        self.assertIs(body["stream"], True)
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertEqual(result.content, "A cat on a mat.")
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.tool_calls, [])

        # The last usage snapshot wins, xAI's exact cost included, and it
        # prices the reply: a non-streaming xAI request is still billed.
        assert result.usage is not None
        self.assertEqual(result.usage["completion_tokens"], 5)
        self.assertEqual(result.usage["cache_read_tokens"], 6144)
        self.assertEqual(result.usage["provider_cost_usd"], Decimal("0.003"))
        cost = compute_session_cost("grok-4.3", result.usage)
        assert cost is not None
        self.assertGreaterEqual(cost.cost_usd, Decimal("0.003"))
        self.assertLess(cost.cost_usd, Decimal("0.0031"))

    def test_assembles_tool_calls_from_their_fragments(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "generate_image",
                    "parameters": {
                        "type": "object",
                        "properties": {"prompt": {"type": "string"}},
                    },
                },
            }
        ]
        first = {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "generate_image", "arguments": '{"prompt":'},
        }
        rest = {"index": 0, "function": {"arguments": '"a cat"}'}}
        body, result = self._invoke(
            [
                _chunk({"role": "assistant", "tool_calls": [first]}),
                _chunk({"tool_calls": [rest]}),
                _chunk({}, finish="tool_calls", usage=_usage(30, ticks=30_000_000)),
            ],
            tools=tools,
        )

        self.assertIs(body["stream"], True)
        self.assertEqual(result.finish_reason, "tool_calls")
        self.assertEqual(
            result.tool_calls,
            [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "generate_image",
                        "arguments": '{"prompt":"a cat"}',
                    },
                }
            ],
        )
        self.assertEqual(result.content, "")
        assert result.usage is not None
        self.assertEqual(result.usage["completion_tokens"], 30)

    def test_xai_http_client_uses_http1(self):
        from unittest.mock import patch

        from tee_gateway import llm_backend
        from tee_gateway.config import ProviderConfig

        seen: dict[str, dict[str, Any]] = {}
        real_client = httpx.Client

        def capture_client(*args: Any, **kwargs: Any) -> httpx.Client:
            base_url = str(kwargs.get("base_url") or "")
            seen[base_url] = dict(kwargs)
            return real_client(*args, **kwargs)

        prev_config = llm_backend.get_provider_config()
        try:
            with patch.object(llm_backend.httpx, "Client", side_effect=capture_client):
                llm_backend.set_provider_config(ProviderConfig(xai_api_key="test-key"))
            self.assertIn(llm_backend.XAI_BASE_URL, seen)
            self.assertIs(seen[llm_backend.XAI_BASE_URL].get("http2"), False)
        finally:
            if prev_config is not None:
                llm_backend.set_provider_config(prev_config)

    def test_openai_compat_stream_closes_underlying_stream_on_early_exit(self):
        from unittest.mock import MagicMock, patch

        class _ClosableStream:
            def __init__(self) -> None:
                self.closed = False

            def __iter__(self):
                yield MagicMock(
                    choices=[
                        MagicMock(
                            finish_reason=None,
                            delta=MagicMock(content="first", tool_calls=None),
                        )
                    ],
                    usage=None,
                )
                yield MagicMock(
                    choices=[
                        MagicMock(
                            finish_reason="stop",
                            delta=MagicMock(content="second", tool_calls=None),
                        )
                    ],
                    usage=None,
                )

            def close(self) -> None:
                self.closed = True

        fake_stream = _ClosableStream()
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = fake_stream

        messages = [{"role": "user", "content": "hi"}]
        opts = build_request_options(
            model="grok-4.3",
            temperature=0.0,
            max_tokens=64,
            messages=messages,
        )
        with (
            httpx.Client() as http_client,
            patch.object(openai_compat, "_make_client", return_value=fake_client),
        ):
            gen = openai_compat.stream(
                messages,
                opts,
                api_key="test-key",
                base_url="https://api.x.ai/v1",
                http_client=http_client,
            )
            first_chunk = next(gen)
            self.assertEqual(first_chunk.text, "first")
            self.assertFalse(fake_stream.closed)
            gen.close()
            self.assertTrue(fake_stream.closed)

    def test_collect_stream_closes_iterator_on_error(self):
        closed = False

        def failing_stream():
            nonlocal closed
            try:
                yield openai_compat.StreamChunk(text="partial")
                raise RuntimeError("mid-stream disconnect")
            finally:
                closed = True

        with self.assertRaisesRegex(RuntimeError, "mid-stream disconnect"):
            openai_compat._collect_stream(failing_stream())
        self.assertTrue(closed)

    def test_anthropic_stream_closes_underlying_stream_on_early_exit(self):
        from unittest.mock import MagicMock, patch

        from tee_gateway.providers import anthropic_provider

        class _ClosableEvents:
            def __init__(self) -> None:
                self.closed = False

            def __iter__(self):
                yield MagicMock(
                    type="content_block_delta",
                    delta=MagicMock(type="text_delta", text="hello"),
                )
                yield MagicMock(
                    type="content_block_delta",
                    delta=MagicMock(type="text_delta", text=" world"),
                )

            def close(self) -> None:
                self.closed = True

        fake_events = _ClosableEvents()
        fake_client = MagicMock()
        fake_client.messages.create.return_value = fake_events

        messages = [{"role": "user", "content": "hi"}]
        opts = build_request_options(
            model="claude-haiku-4-5",
            temperature=0.0,
            max_tokens=64,
            messages=messages,
        )
        with (
            httpx.Client() as http_client,
            patch.object(anthropic_provider, "_make_client", return_value=fake_client),
        ):
            gen = anthropic_provider.stream(
                messages,
                opts,
                api_key="test-key",
                http_client=http_client,
            )
            first_chunk = next(gen)
            self.assertEqual(first_chunk.text, "hello")
            self.assertFalse(fake_events.closed)
            gen.close()
            self.assertTrue(fake_events.closed)

    def test_google_stream_closes_underlying_stream_on_early_exit(self):
        from unittest.mock import MagicMock, patch

        from tee_gateway.providers import google_provider

        class _ClosableResponses:
            def __init__(self) -> None:
                self.closed = False

            def __iter__(self):
                part1 = MagicMock(
                    text="hi", thought=False, function_call=None, inline_data=None
                )
                part2 = MagicMock(
                    text=" there", thought=False, function_call=None, inline_data=None
                )
                yield MagicMock(
                    candidates=[MagicMock(content=MagicMock(parts=[part1]))],
                    usage_metadata=None,
                )
                yield MagicMock(
                    candidates=[MagicMock(content=MagicMock(parts=[part2]))],
                    usage_metadata=None,
                )

            def close(self) -> None:
                self.closed = True

        fake_responses = _ClosableResponses()
        fake_client = MagicMock()
        fake_client.models.generate_content_stream.return_value = fake_responses

        messages = [{"role": "user", "content": "hi"}]
        opts = build_request_options(
            model="gemini-3.5-flash-lite",
            temperature=0.0,
            max_tokens=64,
            messages=messages,
        )
        with patch.object(google_provider, "_make_client", return_value=fake_client):
            gen = google_provider.stream(
                messages,
                opts,
                api_key="test-key",
            )
            first_chunk = next(gen)
            self.assertEqual(first_chunk.text, "hi")
            self.assertFalse(fake_responses.closed)
            gen.close()
            self.assertTrue(fake_responses.closed)


if __name__ == "__main__":
    unittest.main()
