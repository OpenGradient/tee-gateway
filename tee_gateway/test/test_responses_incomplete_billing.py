"""A Responses API stream cut off by ``max_output_tokens`` must still be billed.

OpenAI ends such a stream with ``response.incomplete`` instead of
``response.completed``. Both events carry the final usage, and the
``opengradient`` cost block is computed from it: without usage the reply is
delivered but never charged.
"""

import json
import unittest
from decimal import Decimal
from unittest.mock import Mock, patch

import httpx

from tee_gateway.controllers.chat_controller import create_chat_completion
from tee_gateway.llm_backend import build_request_options
from tee_gateway.providers import openai_compat

_MODEL = "gpt-5.6-luna"
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]
_MESSAGES = [{"role": "user", "content": "What is the weather?"}]
_USAGE = {
    "input_tokens": 1000,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens": 64,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 1064,
}


def _sse(terminal_type: str) -> bytes:
    incomplete = terminal_type == "response.incomplete"
    events = [
        {
            "type": "response.output_text.delta",
            "sequence_number": 0,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "It is",
            "logprobs": [],
        },
        {
            "type": terminal_type,
            "sequence_number": 1,
            "response": {
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "model": _MODEL,
                "status": "incomplete" if incomplete else "completed",
                "incomplete_details": (
                    {"reason": "max_output_tokens"} if incomplete else None
                ),
                "output": [],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "usage": _USAGE,
            },
        },
    ]
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode()


def _provider_stream(terminal_type: str):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(terminal_type),
        )

    opts = build_request_options(
        model=_MODEL,
        temperature=0.0,
        max_tokens=64,
        messages=_MESSAGES,
        tools=_TOOLS,
        force_responses_api=True,
    )
    return openai_compat.stream(
        _MESSAGES,
        opts,
        api_key="test",
        base_url="https://provider.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


class TestResponsesIncompleteBilling(unittest.TestCase):
    def _final_event(self, terminal_type: str) -> dict:
        tee_keys = Mock()
        tee_keys.sign_data.return_value = "c2ln"
        tee_keys.get_tee_id.return_value = "ab" * 32
        request = Mock(is_json=True)
        request.get_json.return_value = {
            "model": _MODEL,
            "messages": _MESSAGES,
            "tools": _TOOLS,
            "max_tokens": 64,
            "stream": True,
        }
        controller = "tee_gateway.controllers.chat_controller"
        with (
            patch(f"{controller}.connexion", Mock(request=request)),
            patch(f"{controller}.get_tee_keys", return_value=tee_keys),
            patch(
                f"{controller}.stream_chat",
                side_effect=lambda *_a, **_k: _provider_stream(terminal_type),
            ),
            patch(
                "tee_gateway.price_feed.get_price_feed",
                return_value=Mock(get_price=Mock(return_value=Decimal("0.10"))),
            ),
        ):
            body = create_chat_completion(None).get_data(as_text=True)
        events = [
            json.loads(line[len("data: ") :])
            for line in body.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        return events[-1]

    def test_truncated_stream_yields_usage(self):
        chunks = list(_provider_stream("response.incomplete"))
        self.assertEqual("".join(c.text for c in chunks), "It is")
        usage = chunks[-1].usage
        assert usage is not None
        self.assertEqual(usage["prompt_tokens"], 1000)
        self.assertEqual(usage["completion_tokens"], 64)

    def test_truncated_stream_costs_the_same_as_a_completed_one(self):
        completed = self._final_event("response.completed")
        truncated = self._final_event("response.incomplete")
        self.assertIn("opengradient", completed)
        self.assertEqual(truncated.get("usage"), completed["usage"])
        self.assertEqual(truncated.get("opengradient"), completed["opengradient"])


if __name__ == "__main__":
    unittest.main()
