import json
import unittest
from unittest.mock import patch, MagicMock

from tee_gateway.controllers.chat_controller import (
    _parse_chat_request as parse_chat_request,
    _chat_request_to_dict as chat_request_to_dict,
)
from tee_gateway.models.create_chat_completion_request import (
    CreateChatCompletionRequest,
)
from tee_gateway.models.chat_completion_request_user_message import (
    ChatCompletionRequestUserMessage,
)


class TestResponseFormatParsing(unittest.TestCase):
    """Tests for response_format parsing from request dicts."""

    def _base_request(self, **overrides):
        d = {
            "model": "gpt-4.1",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        d.update(overrides)
        return d

    def test_no_response_format(self):
        req = parse_chat_request(self._base_request())
        self.assertIsNone(req.response_format)

    def test_text_response_format(self):
        req = parse_chat_request(self._base_request(response_format={"type": "text"}))
        self.assertEqual(req.response_format, {"type": "text"})

    def test_json_object_response_format(self):
        rf = {"type": "json_object"}
        req = parse_chat_request(self._base_request(response_format=rf))
        self.assertEqual(req.response_format, {"type": "json_object"})

    def test_json_schema_response_format(self):
        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "user_info",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"},
                    },
                    "required": ["name", "age"],
                    "additionalProperties": False,
                },
            },
        }
        req = parse_chat_request(self._base_request(response_format=rf))
        self.assertEqual(req.response_format["type"], "json_schema")
        self.assertEqual(req.response_format["json_schema"]["name"], "user_info")
        self.assertTrue(req.response_format["json_schema"]["strict"])


class TestResponseFormatInHashDict(unittest.TestCase):
    """Tests that response_format is included in the TEE hash dict."""

    def _make_request(self, response_format=None):
        return CreateChatCompletionRequest(
            model="gpt-4.1",
            messages=[],
            temperature=1.0,
            response_format=response_format,
        )

    def test_no_response_format_omitted(self):
        req = self._make_request()
        d = chat_request_to_dict(req)
        self.assertNotIn("response_format", d)

    def test_json_object_included(self):
        req = self._make_request(response_format={"type": "json_object"})
        d = chat_request_to_dict(req)
        self.assertIn("response_format", d)
        self.assertEqual(d["response_format"]["type"], "json_object")

    def test_json_schema_included(self):
        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "math_answer",
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "number"}},
                },
            },
        }
        req = self._make_request(response_format=rf)
        d = chat_request_to_dict(req)
        self.assertEqual(d["response_format"], rf)

    def test_hash_deterministic_with_response_format(self):
        rf = {"type": "json_object"}
        req = self._make_request(response_format=rf)
        d1 = json.dumps(chat_request_to_dict(req), sort_keys=True)
        d2 = json.dumps(chat_request_to_dict(req), sort_keys=True)
        self.assertEqual(d1, d2)

    def test_hash_differs_with_and_without_response_format(self):
        req_plain = self._make_request()
        req_json = self._make_request(response_format={"type": "json_object"})
        h1 = json.dumps(chat_request_to_dict(req_plain), sort_keys=True)
        h2 = json.dumps(chat_request_to_dict(req_json), sort_keys=True)
        self.assertNotEqual(h1, h2)

    def test_hash_dict_preserves_multimodal_user_content(self):
        content = [
            {"type": "text", "text": "Describe this image"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,abcd"},
            },
        ]
        req = CreateChatCompletionRequest(
            model="gpt-4.1",
            messages=[ChatCompletionRequestUserMessage(role="user", content=content)],
            temperature=1.0,
        )
        request_dict = chat_request_to_dict(req)
        self.assertEqual(request_dict["messages"][0]["content"], content)

        dumped_once = json.dumps(request_dict, sort_keys=True)
        dumped_twice = json.dumps(chat_request_to_dict(req), sort_keys=True)
        self.assertEqual(dumped_once, dumped_twice)


class TestResponseFormatForwarding(unittest.TestCase):
    """Tests that response_format is forwarded cleanly to invoke_chat."""

    @staticmethod
    def _mock_keys():
        mock_keys = MagicMock()
        mock_keys.sign_data.return_value = "sig"
        mock_keys.get_tee_id.return_value = "abc"
        return mock_keys

    @patch("tee_gateway.controllers.chat_controller.compute_tee_msg_hash")
    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    def test_json_object_forwarded(self, mock_invoke, mock_tee_keys, mock_hash):
        from tee_gateway.controllers.chat_controller import (
            _create_non_streaming_response,
        )
        from tee_gateway.providers.types import ChatResult

        mock_invoke.return_value = ChatResult(content='{"ok": true}')
        mock_hash.return_value = (b"hash", "input_hex", "output_hex")
        mock_tee_keys.return_value = self._mock_keys()

        req = CreateChatCompletionRequest(
            model="gpt-4.1",
            messages=[],
            temperature=1.0,
            response_format={"type": "json_object"},
        )
        _create_non_streaming_response(req)

        self.assertEqual(
            mock_invoke.call_args.kwargs["response_format"], {"type": "json_object"}
        )

    @patch("tee_gateway.controllers.chat_controller.compute_tee_msg_hash")
    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    def test_text_format_drops_response_format(
        self, mock_invoke, mock_tee_keys, mock_hash
    ):
        from tee_gateway.controllers.chat_controller import (
            _create_non_streaming_response,
        )
        from tee_gateway.providers.types import ChatResult

        mock_invoke.return_value = ChatResult(content="test")
        mock_hash.return_value = (b"hash", "input_hex", "output_hex")
        mock_tee_keys.return_value = self._mock_keys()

        req = CreateChatCompletionRequest(
            model="gpt-4.1",
            messages=[],
            temperature=1.0,
            response_format={"type": "text"},
        )
        _create_non_streaming_response(req)

        self.assertIsNone(mock_invoke.call_args.kwargs["response_format"])

    @patch("tee_gateway.controllers.chat_controller.compute_tee_msg_hash")
    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    def test_json_schema_forwarded_with_tools(
        self, mock_invoke, mock_tee_keys, mock_hash
    ):
        from tee_gateway.controllers.chat_controller import (
            _create_non_streaming_response,
        )
        from tee_gateway.providers.types import ChatResult

        mock_invoke.return_value = ChatResult(content='{"result": 42}')
        mock_hash.return_value = (b"hash", "input_hex", "output_hex")
        mock_tee_keys.return_value = self._mock_keys()

        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "user_info",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"},
                    },
                    "required": ["name", "age"],
                    "additionalProperties": False,
                },
            },
        }
        req = CreateChatCompletionRequest(
            model="gpt-4.1",
            messages=[],
            temperature=1.0,
            tools=[
                {"type": "function", "function": {"name": "calc", "parameters": {}}}
            ],
            response_format=rf,
        )
        _create_non_streaming_response(req)

        self.assertEqual(mock_invoke.call_args.kwargs["response_format"], rf)
        self.assertEqual(len(mock_invoke.call_args.kwargs["tools"]), 1)


class TestAnthropicStructuredOutputPayload(unittest.TestCase):
    """Tests Anthropic native output_config payload conversion."""

    def test_json_schema_maps_to_output_config(self):
        from tee_gateway.llm_backend import build_request_options
        from tee_gateway.providers.anthropic_provider import build_anthropic_payload

        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "person",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"},
                    },
                    "required": ["name", "age"],
                    "additionalProperties": False,
                },
            },
        }
        msgs = [{"role": "user", "content": "Extract person"}]
        opts = build_request_options(
            model="claude-sonnet-4-5",
            temperature=0.0,
            max_tokens=1024,
            messages=msgs,
            response_format=rf,
        )
        payload = build_anthropic_payload(msgs, opts, stream=False)
        self.assertEqual(
            payload["output_config"],
            {
                "format": {
                    "type": "json_schema",
                    "schema": rf["json_schema"]["schema"],
                }
            },
        )

    def test_json_object_raises_for_anthropic(self):
        from tee_gateway.llm_backend import build_request_options
        from tee_gateway.providers.anthropic_provider import build_anthropic_payload

        msgs = [{"role": "user", "content": "Extract person"}]
        opts = build_request_options(
            model="claude-sonnet-4-5",
            temperature=0.0,
            max_tokens=1024,
            messages=msgs,
            response_format={"type": "json_object"},
        )
        with self.assertRaises(ValueError) as ctx:
            build_anthropic_payload(msgs, opts, stream=False)
        self.assertIn("json_object", str(ctx.exception))
        self.assertIn("json_schema", str(ctx.exception))


class TestStreamingAnthropicStructuredOutput(unittest.TestCase):
    """Tests SSE output of Anthropic structured output in the streaming path."""

    def _consume_sse(self, response) -> list[dict]:
        events = []
        for line in response.response:
            if isinstance(line, bytes):
                line = line.decode()
            line = line.strip()
            if line.startswith("data: "):
                payload = line[6:]
                if payload != "[DONE]":
                    events.append(json.loads(payload))
        return events

    @patch("tee_gateway.controllers.chat_controller.compute_tee_msg_hash")
    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    def test_anthropic_structured_content_usage_and_tee_hash(
        self, mock_invoke, mock_tee_keys, mock_hash
    ):
        from tee_gateway.controllers.chat_controller import _create_streaming_response
        from tee_gateway.providers.types import ChatResult

        mock_invoke.return_value = ChatResult(
            content='{"name": "Alice", "age": 30}',
            usage={"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
        )
        mock_hash.return_value = (b"hash", "input_hex", "output_hex")
        mock_keys = MagicMock()
        mock_keys.sign_data.return_value = "sig"
        mock_keys.get_tee_id.return_value = "abc"
        mock_tee_keys.return_value = mock_keys

        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "person",
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"},
                    },
                    "required": ["name", "age"],
                    "additionalProperties": False,
                },
            },
        }
        req = CreateChatCompletionRequest(
            model="claude-sonnet-4-5",
            messages=[],
            temperature=1.0,
            stream=True,
            response_format=rf,
        )

        resp = _create_streaming_response(req)
        events = self._consume_sse(resp)

        delta_content = events[0]["choices"][0]["delta"]["content"]
        self.assertEqual(json.loads(delta_content), {"name": "Alice", "age": 30})

        final_chunk = events[-1]
        self.assertIn("tee_signature", final_chunk)
        self.assertEqual(final_chunk["usage"]["prompt_tokens"], 50)
        self.assertEqual(final_chunk["usage"]["completion_tokens"], 20)
        self.assertEqual(final_chunk["usage"]["total_tokens"], 70)

        _, output_content_arg, _ = mock_hash.call_args[0]
        self.assertEqual(json.loads(output_content_arg), {"name": "Alice", "age": 30})


class TestJsonObjectKeywordInjection(unittest.TestCase):
    """OpenAI rejects json_object unless the word 'json' appears in messages."""

    @staticmethod
    def _mock_keys():
        mock_keys = MagicMock()
        mock_keys.sign_data.return_value = "sig"
        mock_keys.get_tee_id.return_value = "abc"
        return mock_keys

    @patch("tee_gateway.controllers.chat_controller.compute_tee_msg_hash")
    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    def test_system_message_injected_when_no_json_keyword(
        self, mock_invoke, mock_tee_keys, mock_hash
    ):
        from tee_gateway.controllers.chat_controller import (
            _create_non_streaming_response,
        )
        from tee_gateway.providers.types import ChatResult

        mock_invoke.return_value = ChatResult(content='{"ok": true}')
        mock_hash.return_value = (b"hash", "in_hex", "out_hex")
        mock_tee_keys.return_value = self._mock_keys()

        req = CreateChatCompletionRequest(
            model="gpt-4.1",
            messages=[
                ChatCompletionRequestUserMessage(
                    role="user", content="Tell me about a fictional person."
                )
            ],
            temperature=1.0,
            response_format={"type": "json_object"},
        )
        _create_non_streaming_response(req)

        called_messages = mock_invoke.call_args[0][0]
        self.assertEqual(called_messages[0]["role"], "system")
        self.assertIn("json", called_messages[0]["content"].lower())

    @patch("tee_gateway.controllers.chat_controller.compute_tee_msg_hash")
    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    def test_system_message_not_injected_when_json_already_present(
        self, mock_invoke, mock_tee_keys, mock_hash
    ):
        from tee_gateway.controllers.chat_controller import (
            _create_non_streaming_response,
        )
        from tee_gateway.providers.types import ChatResult

        mock_invoke.return_value = ChatResult(content='{"ok": true}')
        mock_hash.return_value = (b"hash", "in_hex", "out_hex")
        mock_tee_keys.return_value = self._mock_keys()

        req = CreateChatCompletionRequest(
            model="gpt-4.1",
            messages=[
                ChatCompletionRequestUserMessage(
                    role="user", content="Return a JSON object."
                )
            ],
            temperature=1.0,
            response_format={"type": "json_object"},
        )
        _create_non_streaming_response(req)

        called_messages = mock_invoke.call_args[0][0]
        self.assertEqual(called_messages[0]["role"], "user")

    @patch("tee_gateway.controllers.chat_controller.compute_tee_msg_hash")
    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.stream_chat")
    def test_injection_in_streaming_path(self, mock_stream, mock_tee_keys, mock_hash):
        from tee_gateway.controllers.chat_controller import _create_streaming_response
        from tee_gateway.providers.types import StreamChunk

        mock_stream.return_value = iter(
            [
                StreamChunk(
                    text='{"ok": true}',
                    usage={
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                )
            ]
        )
        mock_hash.return_value = (b"hash", "in_hex", "out_hex")
        mock_tee_keys.return_value = self._mock_keys()

        req = CreateChatCompletionRequest(
            model="gpt-4.1",
            messages=[
                ChatCompletionRequestUserMessage(
                    role="user", content="Tell me about a fictional person."
                )
            ],
            temperature=1.0,
            stream=True,
            response_format={"type": "json_object"},
        )
        resp = _create_streaming_response(req)
        list(resp.response)

        called_messages = mock_stream.call_args[0][0]
        self.assertEqual(called_messages[0]["role"], "system")
        self.assertIn("json", called_messages[0]["content"].lower())


if __name__ == "__main__":
    unittest.main()
