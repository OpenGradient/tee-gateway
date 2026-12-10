import unittest
from unittest.mock import patch, Mock

from tee_gateway.controllers.chat_controller import (
    _parse_chat_request as parse_chat_request,
    _parse_message as parse_message,
    create_chat_completion,
)
from tee_gateway.models import (
    ChatCompletionRequestToolMessage,
    ChatCompletionRequestFunctionMessage,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


from tee_gateway.providers.types import ChatResult


def _make_chat_result(content="", tool_calls=None, usage=None) -> ChatResult:
    """Minimal ChatResult returned by invoke_chat()."""
    return ChatResult(
        content=content,
        tool_calls=tool_calls or [],
        usage=usage or {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    )


def _make_mock_tee_keys() -> Mock:
    mock_tee = Mock()
    mock_tee.sign_data.return_value = "bW9ja3NpZ25hdHVyZQ=="  # base64("mocksignature")
    mock_tee.get_tee_id.return_value = "abcdef01" * 8  # 64 hex chars
    return mock_tee


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestToolForwarding(unittest.TestCase):
    """Unit tests for tool forwarding functionality"""

    # ------------------------------------------------------------------
    # Parsing tests — pure functions, no mocking required
    # ------------------------------------------------------------------

    def test_parse_tool_message(self):
        """Test that tool messages are parsed correctly"""
        message_dict = {
            "role": "tool",
            "content": "The weather is sunny",
            "tool_call_id": "call_123",
        }
        result = parse_message(message_dict)
        self.assertIsInstance(result, ChatCompletionRequestToolMessage)
        self.assertEqual(result.role, "tool")
        self.assertEqual(result.content, "The weather is sunny")
        self.assertEqual(result.tool_call_id, "call_123")

    def test_parse_function_message(self):
        """Test that function messages are parsed correctly"""
        message_dict = {
            "role": "function",
            "content": "Result from function",
            "name": "get_weather",
        }
        result = parse_message(message_dict)
        self.assertIsInstance(result, ChatCompletionRequestFunctionMessage)
        self.assertEqual(result.role, "function")
        self.assertEqual(result.content, "Result from function")
        self.assertEqual(result.name, "get_weather")

    def test_parse_chat_request_with_tools(self):
        """Test that tools are parsed from request"""
        request_dict = {
            "model": "gpt-4.1",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the weather",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            "tool_choice": "auto",
        }
        result = parse_chat_request(request_dict)
        self.assertEqual(result.model, "gpt-4.1")
        self.assertIsNotNone(result.tools)
        self.assertEqual(len(result.tools), 1)
        self.assertEqual(result.tool_choice, "auto")

    # ------------------------------------------------------------------
    # Integration tests — mock invoke_chat and TEE keys
    # ------------------------------------------------------------------

    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    @patch("tee_gateway.controllers.chat_controller.connexion")
    def test_tools_forwarded_to_backend(
        self, mock_connexion, mock_invoke_chat, mock_get_tee_keys
    ):
        """Tools in the request must be forwarded to invoke_chat()."""
        mock_connexion.request.is_json = True
        mock_connexion.request.get_json.return_value = {
            "model": "gpt-4.1",
            "messages": [{"role": "user", "content": "What is the weather?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a location",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                        "strict": False,
                    },
                }
            ],
            "stream": False,
        }

        mock_invoke_chat.return_value = _make_chat_result(
            content="The weather is sunny."
        )
        mock_get_tee_keys.return_value = _make_mock_tee_keys()

        result = create_chat_completion(None)

        mock_invoke_chat.assert_called_once()
        self.assertEqual(len(mock_invoke_chat.call_args.kwargs["tools"]), 1)
        self.assertIn("choices", result)
        self.assertEqual(len(result["choices"]), 1)

    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    @patch("tee_gateway.controllers.chat_controller.connexion")
    def test_tool_calls_extracted_from_response(
        self, mock_connexion, mock_invoke_chat, mock_get_tee_keys
    ):
        """Tool calls returned by the model must appear in the response choices."""
        mock_connexion.request.is_json = True
        mock_connexion.request.get_json.return_value = {
            "model": "gpt-4.1",
            "messages": [{"role": "user", "content": "What is the weather?"}],
            "stream": False,
        }

        mock_invoke_chat.return_value = _make_chat_result(
            content="",
            tool_calls=[
                {
                    "id": "call_abc123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "San Francisco"}',
                    },
                }
            ],
        )
        mock_get_tee_keys.return_value = _make_mock_tee_keys()

        response = create_chat_completion(None)

        self.assertIn("choices", response)
        message = response["choices"][0]["message"]
        self.assertEqual(response["choices"][0]["finish_reason"], "tool_calls")
        self.assertIn("tool_calls", message)
        self.assertEqual(len(message["tool_calls"]), 1)
        tc = message["tool_calls"][0]
        self.assertEqual(tc["id"], "call_abc123")
        self.assertEqual(tc["type"], "function")
        self.assertEqual(tc["function"]["name"], "get_weather")

    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    @patch("tee_gateway.controllers.chat_controller.connexion")
    def test_tool_message_forwarded_to_backend(
        self, mock_connexion, mock_invoke_chat, mock_get_tee_keys
    ):
        """A conversation containing tool messages must be passed to invoke_chat()."""
        mock_connexion.request.is_json = True
        mock_connexion.request.get_json.return_value = {
            "model": "gpt-4.1",
            "messages": [
                {"role": "user", "content": "What is the weather in SF?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_abc123",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"location": "San Francisco"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "content": '{"temperature": 72, "condition": "sunny"}',
                    "tool_call_id": "call_abc123",
                },
            ],
            "stream": False,
        }

        mock_invoke_chat.return_value = _make_chat_result(
            content="The weather in San Francisco is 72°F and sunny."
        )
        mock_get_tee_keys.return_value = _make_mock_tee_keys()

        result = create_chat_completion(None)

        mock_invoke_chat.assert_called_once()
        forwarded_messages = mock_invoke_chat.call_args[0][0]
        self.assertEqual(len(forwarded_messages), 3)

        self.assertIn("choices", result)
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")

    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    @patch("tee_gateway.controllers.chat_controller.connexion")
    def test_tee_metadata_in_response(
        self, mock_connexion, mock_invoke_chat, mock_get_tee_keys
    ):
        """Every chat completion response must include TEE signature fields."""
        mock_connexion.request.is_json = True
        mock_connexion.request.get_json.return_value = {
            "model": "gpt-4.1",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        }

        mock_invoke_chat.return_value = _make_chat_result(content="Hello!")
        mock_tee = _make_mock_tee_keys()
        mock_get_tee_keys.return_value = mock_tee

        result = create_chat_completion(None)

        # All four TEE attestation fields must be present
        self.assertIn("tee_signature", result)
        self.assertIn("tee_request_hash", result)
        self.assertIn("tee_output_hash", result)
        self.assertIn("tee_timestamp", result)
        self.assertIn("tee_id", result)
        # The signature must have been produced by sign_data()
        self.assertEqual(result["tee_signature"], "bW9ja3NpZ25hdHVyZQ==")
        # tee_id must carry the 0x prefix
        self.assertTrue(result["tee_id"].startswith("0x"))

    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    @patch("tee_gateway.controllers.chat_controller.connexion")
    def test_gpt56_with_tools_forces_responses_api(
        self, mock_connexion, mock_invoke_chat, mock_get_tee_keys
    ):
        """gpt-5.6 models must use the Responses API when tools are bound
        (Chat Completions rejects tools + default reasoning_effort)."""
        mock_connexion.request.is_json = True
        mock_connexion.request.get_json.return_value = {
            "model": "gpt-5.6-luna",
            "messages": [{"role": "user", "content": "What is the weather?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a location",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    },
                }
            ],
            "stream": False,
        }

        mock_invoke_chat.return_value = _make_chat_result(content="Sunny.")
        mock_get_tee_keys.return_value = _make_mock_tee_keys()

        create_chat_completion(None)

        self.assertTrue(mock_invoke_chat.call_args.kwargs["force_responses_api"])
        self.assertIsNotNone(mock_invoke_chat.call_args.kwargs["tools"])

    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    @patch("tee_gateway.controllers.chat_controller.connexion")
    def test_gpt56_without_tools_stays_on_chat_completions(
        self, mock_connexion, mock_invoke_chat, mock_get_tee_keys
    ):
        """gpt-5.6 without tools has no conflict, so the Responses API is not forced."""
        mock_connexion.request.is_json = True
        mock_connexion.request.get_json.return_value = {
            "model": "gpt-5.6-luna",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        }

        mock_invoke_chat.return_value = _make_chat_result(content="Hi!")
        mock_get_tee_keys.return_value = _make_mock_tee_keys()

        create_chat_completion(None)

        self.assertFalse(mock_invoke_chat.call_args.kwargs["force_responses_api"])

    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    @patch("tee_gateway.controllers.chat_controller.connexion")
    def test_non_reasoning_model_with_tools_stays_on_chat_completions(
        self, mock_connexion, mock_invoke_chat, mock_get_tee_keys
    ):
        """A non-gpt-5.6 model (gpt-4.1) with tools must NOT force the Responses API."""
        mock_connexion.request.is_json = True
        mock_connexion.request.get_json.return_value = {
            "model": "gpt-4.1",
            "messages": [{"role": "user", "content": "What is the weather?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            "stream": False,
        }

        mock_invoke_chat.return_value = _make_chat_result(content="Sunny.")
        mock_get_tee_keys.return_value = _make_mock_tee_keys()

        create_chat_completion(None)

        self.assertFalse(mock_invoke_chat.call_args.kwargs["force_responses_api"])

    @patch("tee_gateway.controllers.chat_controller.get_tee_keys")
    @patch("tee_gateway.controllers.chat_controller.invoke_chat")
    @patch("tee_gateway.controllers.chat_controller.connexion")
    def test_error_handling_when_model_raises(
        self, mock_connexion, mock_invoke_chat, mock_get_tee_keys
    ):
        """An exception from invoke_chat() must produce a 500 error response."""
        mock_connexion.request.is_json = True
        mock_connexion.request.get_json.return_value = {
            "model": "gpt-4.1",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        }

        mock_invoke_chat.side_effect = RuntimeError("Connection failed")
        mock_get_tee_keys.return_value = _make_mock_tee_keys()

        result, status_code = create_chat_completion(None)

        self.assertEqual(status_code, 500)
        self.assertIn("error", result)


if __name__ == "__main__":
    unittest.main()
