import json
import time
import uuid
import logging

import connexion
from flask import Response
from typing import Any

from tee_gateway.models.create_chat_completion_request import (
    CreateChatCompletionRequest,
)
from tee_gateway.models.create_chat_completion_response import (
    CreateChatCompletionResponse,
)
from tee_gateway.models import (
    ChatCompletionRequestUserMessage,
    ChatCompletionRequestSystemMessage,
    ChatCompletionRequestAssistantMessage,
    ChatCompletionRequestToolMessage,
    ChatCompletionRequestFunctionMessage,
)

from tee_gateway.tee_manager import get_tee_keys, compute_tee_msg_hash
from tee_gateway.llm_backend import (
    AttachmentValidationError,
    canonical_user_content,
    convert_messages,
    get_provider_from_model,
    invoke_chat,
    openai_usage,
    stream_chat,
    validate_attachments,
    validate_reasoning_effort,
)
from tee_gateway.image_generation import (
    aspect_ratio_params,
    create_image_generation_response,
    create_image_generation_streaming_response,
    validate_aspect_ratio,
    validate_resolution,
)
from tee_gateway.errors import describe_exception, error_response
from tee_gateway.model_registry import get_model_config
from tee_gateway.moderation import (
    ModerationOutcome,
    moderate_messages,
    should_moderate_model,
)
from tee_gateway.pricing import compute_session_cost

logger = logging.getLogger(__name__)


def create_chat_completion(body):
    """Create a chat completion (streaming or non-streaming)."""
    if not connexion.request.is_json:
        return {
            "error": "Unsupported Media Type",
            "message": "Request must be application/json",
        }, 415

    chat_request: CreateChatCompletionRequest = _parse_chat_request(
        connexion.request.get_json()
    )

    # Reject attachments the target model can't handle before doing provider work.
    try:
        validate_attachments(chat_request.messages, chat_request.model)
    except AttachmentValidationError as e:
        return {"error": "Invalid attachment", "message": str(e)}, 400

    # A resolution tier or ratio the target model can't produce is a client
    # error, so both are caught here rather than surfacing from the provider
    # call as a 500. Resolution first: the ratio resolves through its tier.
    try:
        validate_resolution(chat_request.model, chat_request.resolution)
    except ValueError as e:
        return {"error": "Invalid resolution", "message": str(e)}, 400
    try:
        validate_reasoning_effort(chat_request.reasoning_effort)
    except ValueError as e:
        return {"error": "Invalid reasoning_effort", "message": str(e)}, 400
    try:
        validate_aspect_ratio(
            chat_request.model, chat_request.aspect_ratio, chat_request.resolution
        )
    except ValueError as e:
        return {"error": "Invalid aspect_ratio", "message": str(e)}, 400

    # Score the newest user turn of image requests before any provider work
    # (text chat is not moderated — see moderation.should_moderate_model).
    moderation = (
        moderate_messages(chat_request.messages)
        if should_moderate_model(chat_request.model)
        else None
    )
    if moderation is not None and moderation.blocked:
        return (
            {
                "error": "Content policy violation",
                "message": (
                    "This request was flagged by content moderation for a "
                    "prohibited category and was not forwarded to the model "
                    "provider."
                ),
                "code": "moderation_blocked",
                "moderation": moderation.to_response_dict(),
            },
            451,
            moderation.headers(),
        )

    if chat_request.stream:
        return _create_streaming_response(chat_request, moderation)
    else:
        return _create_non_streaming_response(chat_request, moderation)


def _build_tools_list(
    chat_request: CreateChatCompletionRequest,
) -> list[dict[str, Any]]:
    """Normalize the caller's function tools into OpenAI tool dicts.

    Web search is deliberately NOT handled here: the ``web_search`` request flag
    is a deprecated no-op (search moved to the dedicated ``/v1/web_search``
    endpoint, driven by the client's own tool loop).
    """
    tools_list: list[dict[str, Any]] = []
    if chat_request.tools:
        for tool in chat_request.tools:
            if isinstance(tool, dict):
                func = tool.get("function", {})
                tools_list.append(
                    {"type": tool.get("type", "function"), "function": func}
                )
            else:
                tools_list.append(tool)

    return tools_list


def _needs_responses_api_for_tools(provider: str, cfg, tools_list: list) -> bool:
    """Whether this request must use OpenAI's Responses API because of tools.

    The gpt-5.6 family (``responses_api_for_tools=True``) rejects function tools
    combined with its default ``reasoning_effort`` on the Chat Completions
    endpoint; the Responses API supports both together.
    """
    return (
        provider == "openai"
        and getattr(cfg, "responses_api_for_tools", False)
        and bool(tools_list)
    )


def _normalize_response_format(rf) -> dict:
    """Coerce response_format to a plain dict, preserving all fields including json_schema."""
    if isinstance(rf, dict):
        return rf
    if hasattr(rf, "model_dump"):
        return rf.model_dump()
    return vars(rf)


def _messages_contain_json_word(messages: list[dict[str, Any]]) -> bool:
    """Return True if any message content contains the word 'json' (case-insensitive)."""
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            if "json" in content.lower():
                return True
        elif isinstance(content, list):
            for part in content:
                text = part.get("text", "") if isinstance(part, dict) else str(part)
                if "json" in text.lower():
                    return True
    return False


def _prepare_chat_call(
    chat_request: CreateChatCompletionRequest,
) -> tuple[
    str,
    Any,
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any] | None,
    dict[str, Any] | None,
]:
    """Resolve provider, config, normalized messages, tools, image_config, response_format."""
    provider = get_provider_from_model(chat_request.model)
    cfg = get_model_config(chat_request.model)
    tools_list = _build_tools_list(chat_request)

    image_config: dict[str, Any] | None = None
    if cfg.image_output:
        image_config = aspect_ratio_params(cfg, chat_request.aspect_ratio) or None

    rf_dict: dict[str, Any] | None = None
    if chat_request.response_format:
        rf = _normalize_response_format(chat_request.response_format)
        if rf.get("type", "text") != "text":
            rf_dict = rf

    messages = convert_messages(chat_request.messages)

    # OpenAI (and compatible providers) require the word "json" to appear
    # somewhere in the messages when response_format.type == "json_object".
    if rf_dict and provider != "anthropic" and rf_dict.get("type") == "json_object":
        if not _messages_contain_json_word(messages):
            messages = [
                {"role": "system", "content": "Respond in JSON format."}
            ] + messages

    return provider, cfg, messages, tools_list, image_config, rf_dict


def _create_non_streaming_response(
    chat_request: CreateChatCompletionRequest,
    moderation: ModerationOutcome | None = None,
):
    """Handle non-streaming chat completion via direct provider SDK call."""
    try:
        logger.info("=" * 80)
        logger.info(f"Chat request for model: {chat_request.model}")
        logger.info(f"Number of messages: {len(chat_request.messages)}")

        cfg = get_model_config(chat_request.model)
        request_dict = _chat_request_to_dict(chat_request)
        request_bytes = json.dumps(request_dict, sort_keys=True).encode("utf-8")

        if cfg.image_generation:
            return create_image_generation_response(
                chat_request, request_bytes, moderation
            )

        provider, cfg, messages, tools_list, image_config, rf_dict = _prepare_chat_call(
            chat_request
        )

        result = invoke_chat(
            messages,
            model=chat_request.model,
            temperature=(
                float(chat_request.temperature)
                if chat_request.temperature is not None
                else 0.0
            ),
            max_tokens=chat_request.max_tokens or 4096,
            tools=tools_list,
            response_format=rf_dict,
            reasoning_effort=chat_request.reasoning_effort,
            image_config=image_config,
            force_responses_api=_needs_responses_api_for_tools(
                provider, cfg, tools_list
            ),
            enable_prompt_cache=True,
        )

        content_str = result.content
        message_dict: dict[str, Any] = {
            "role": "assistant",
            "content": content_str,
        }
        if result.images:
            message_dict["images"] = result.images

        finish_reason = result.finish_reason or "stop"
        if result.tool_calls:
            finish_reason = "tool_calls"
            message_dict["tool_calls"] = result.tool_calls

        if finish_reason == "tool_calls" and message_dict.get("tool_calls"):
            response_content = json.dumps(message_dict["tool_calls"], sort_keys=True)
        else:
            response_content = content_str

        timestamp = int(time.time())
        msg_hash, input_hash_hex, output_hash_hex = compute_tee_msg_hash(
            request_bytes, response_content, timestamp
        )
        tee_keys = get_tee_keys()
        signature = tee_keys.sign_data(msg_hash)

        openai_response: dict[str, Any] = {
            "id": f"chatcmpl-{uuid.uuid4()}",
            "object": "chat.completion",
            "created": timestamp,
            "model": chat_request.model,
            "choices": [
                {
                    "index": 0,
                    "message": message_dict,
                    "finish_reason": finish_reason,
                }
            ],
            "tee_signature": signature,
            "tee_request_hash": input_hash_hex,
            "tee_output_hash": output_hash_hex,
            "tee_timestamp": timestamp,
            "tee_id": f"0x{tee_keys.get_tee_id()}",
        }

        logger.debug(
            f"Response Final\n\tTEE Signature: {signature}\n\tTEE request hash: {input_hash_hex}\n\tTEE output hash: {output_hash_hex}\n\tTEE timestamp: {timestamp}\n\tTEE ID: 0x{tee_keys.get_tee_id()}"
        )

        usage = result.usage
        if usage:
            openai_response["usage"] = openai_usage(
                usage["prompt_tokens"],
                usage["completion_tokens"],
                usage["total_tokens"],
                usage.get("cache_read_tokens", 0),
                usage.get("cache_write_tokens", 0),
            )
            cost = compute_session_cost(chat_request.model, usage)
            if cost is not None:
                openai_response["opengradient"] = cost.model_dump(mode="json")
        else:
            logger.error(
                "Provider usage missing model=%s provider=%s source=non_stream",
                chat_request.model,
                provider,
            )

        if moderation is not None and moderation.checked:
            openai_response["moderation"] = moderation.to_response_dict()

        CreateChatCompletionResponse.from_dict(openai_response)
        if moderation is not None and moderation.flagged:
            return openai_response, 200, moderation.headers()
        return openai_response

    except Exception as e:
        logger.error(f"Chat completion error: {str(e)}", exc_info=True)
        return error_response(e, fallback="Request processing failed")


def _create_streaming_response(
    chat_request: CreateChatCompletionRequest,
    moderation: ModerationOutcome | None = None,
):
    """Handle streaming chat completion via direct provider SDK call."""
    try:
        cfg = get_model_config(chat_request.model)
        request_dict = _chat_request_to_dict(chat_request)
        request_bytes = json.dumps(request_dict, sort_keys=True).encode("utf-8")

        if cfg.image_generation:
            return create_image_generation_streaming_response(
                chat_request, request_bytes, moderation
            )

        provider, cfg, messages, tools_list, image_config, rf_dict = _prepare_chat_call(
            chat_request
        )
        # OpenAI and Anthropic stream tool calls as JSON fragments that must be
        # buffered and flushed once complete. Gemini emits complete tool calls.
        buffer_tool_calls = provider in ("openai", "anthropic")
        tee_keys = get_tee_keys()

        # Anthropic structured output: validate response_format upfront (before
        # locking HTTP 200) and emit the schema-validated JSON in one chunk.
        anthropic_structured_result = None
        if rf_dict is not None and provider == "anthropic":
            anthropic_structured_result = invoke_chat(
                messages,
                model=chat_request.model,
                temperature=(
                    float(chat_request.temperature)
                    if chat_request.temperature is not None
                    else 0.0
                ),
                max_tokens=chat_request.max_tokens or 4096,
                tools=tools_list,
                response_format=rf_dict,
                reasoning_effort=chat_request.reasoning_effort,
                image_config=image_config,
                force_responses_api=False,
                enable_prompt_cache=True,
            )

        def generate():
            full_content = ""
            final_usage: dict[str, Any] | None = None
            buffered_tool_calls: dict[int, dict[str, Any]] = {}
            finish_reason = "stop"
            generated_images: list[str] = []

            try:
                if anthropic_structured_result is not None:
                    full_content = anthropic_structured_result.content
                    final_usage = anthropic_structured_result.usage
                    data = {
                        "choices": [
                            {
                                "delta": {"content": full_content, "role": "assistant"},
                                "index": 0,
                                "finish_reason": None,
                            }
                        ],
                        "model": chat_request.model,
                    }
                    yield f"data: {json.dumps(data)}\n\n"
                    chunks_iter: Any = ()
                else:
                    chunks_iter = stream_chat(
                        messages,
                        model=chat_request.model,
                        temperature=(
                            float(chat_request.temperature)
                            if chat_request.temperature is not None
                            else 0.0
                        ),
                        max_tokens=chat_request.max_tokens or 4096,
                        tools=tools_list,
                        response_format=rf_dict,
                        reasoning_effort=chat_request.reasoning_effort,
                        image_config=image_config,
                        force_responses_api=_needs_responses_api_for_tools(
                            provider, cfg, tools_list
                        ),
                        enable_prompt_cache=True,
                    )

                for chunk in chunks_iter:
                    if chunk.text:
                        full_content += chunk.text
                        data = {
                            "choices": [
                                {
                                    "delta": {
                                        "content": chunk.text,
                                        "role": "assistant",
                                    },
                                    "index": 0,
                                    "finish_reason": None,
                                }
                            ],
                            "model": chat_request.model,
                        }
                        yield f"data: {json.dumps(data)}\n\n"

                    if chunk.images:
                        generated_images.extend(chunk.images)

                    if chunk.tool_call_deltas:
                        finish_reason = "tool_calls"
                        for tc_delta in chunk.tool_call_deltas:
                            tc_index = tc_delta.get("index", 0)
                            if tc_index not in buffered_tool_calls:
                                buffered_tool_calls[tc_index] = {
                                    "id": tc_delta.get("id", ""),
                                    "type": "function",
                                    "function": {
                                        "name": tc_delta.get("name", ""),
                                        "arguments": "",
                                    },
                                }
                            if tc_delta.get("id"):
                                buffered_tool_calls[tc_index]["id"] = tc_delta["id"]
                            if tc_delta.get("name"):
                                buffered_tool_calls[tc_index]["function"]["name"] = (
                                    tc_delta["name"]
                                )
                            if tc_delta.get("arguments"):
                                buffered_tool_calls[tc_index]["function"][
                                    "arguments"
                                ] += tc_delta["arguments"]

                            if not buffer_tool_calls:
                                delta: dict[str, Any] = {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "index": tc_index,
                                            "type": "function",
                                            "function": {},
                                        }
                                    ],
                                }
                                if tc_delta.get("id"):
                                    delta["tool_calls"][0]["id"] = tc_delta["id"]
                                if tc_delta.get("name"):
                                    delta["tool_calls"][0]["function"]["name"] = (
                                        tc_delta["name"]
                                    )
                                if tc_delta.get("arguments"):
                                    delta["tool_calls"][0]["function"]["arguments"] = (
                                        tc_delta["arguments"]
                                    )
                                if not delta["tool_calls"][0]["function"]:
                                    del delta["tool_calls"][0]["function"]
                                data = {
                                    "choices": [
                                        {
                                            "delta": delta,
                                            "index": 0,
                                            "finish_reason": None,
                                        }
                                    ],
                                    "model": chat_request.model,
                                }
                                yield f"data: {json.dumps(data)}\n\n"

                    # Every provider adapter emits complete usage snapshots (not
                    # per-chunk increments), so keeping the latest snapshot works
                    # uniformly across OpenAI, Anthropic, Gemini, xAI, OpenRouter,
                    # and Refuseless without double-counting.
                    if chunk.usage:
                        final_usage = chunk.usage

                if buffer_tool_calls and buffered_tool_calls:
                    for tc_index, tc in buffered_tool_calls.items():
                        delta = {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": tc_index,
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": {
                                        "name": tc["function"]["name"],
                                        "arguments": tc["function"]["arguments"],
                                    },
                                }
                            ],
                        }
                        data = {
                            "choices": [
                                {"delta": delta, "index": 0, "finish_reason": None}
                            ],
                            "model": chat_request.model,
                        }
                        yield f"data: {json.dumps(data)}\n\n"

                timestamp = int(time.time())
                if finish_reason == "tool_calls" and buffered_tool_calls:
                    tool_calls_list = [
                        buffered_tool_calls[k]
                        for k in sorted(buffered_tool_calls.keys())
                    ]
                    output_content = json.dumps(tool_calls_list, sort_keys=True)
                else:
                    output_content = full_content

                msg_hash, input_hash_hex, output_hash_hex = compute_tee_msg_hash(
                    request_bytes, output_content, timestamp
                )
                tee_signature = tee_keys.sign_data(msg_hash)

                final_data: dict[str, Any] = {
                    "choices": [
                        {"delta": {}, "index": 0, "finish_reason": finish_reason}
                    ],
                    "model": chat_request.model,
                    "tee_signature": tee_signature,
                    "tee_timestamp": timestamp,
                    "tee_request_hash": input_hash_hex,
                    "tee_output_hash": output_hash_hex,
                    "tee_id": f"0x{tee_keys.get_tee_id()}",
                }
                if generated_images:
                    final_data["images"] = generated_images
                if moderation is not None and moderation.checked:
                    final_data["moderation"] = moderation.to_response_dict()

                logger.debug(
                    f"Response Final\n\tTEE Signature: {tee_signature}\n\tTEE request hash: {input_hash_hex}\n\tTEE output hash: {output_hash_hex}\n\tTEE timestamp: {timestamp}\n\tTEE ID: 0x{tee_keys.get_tee_id()}"
                )

                if final_usage:
                    final_data["usage"] = openai_usage(
                        final_usage.get("prompt_tokens", 0),
                        final_usage.get("completion_tokens", 0),
                        final_usage.get("total_tokens", 0),
                        final_usage.get("cache_read_tokens", 0),
                        final_usage.get("cache_write_tokens", 0),
                    )
                    cost = compute_session_cost(chat_request.model, final_usage)
                    if cost is not None:
                        final_data["opengradient"] = cost.model_dump(mode="json")
                    logger.info(
                        f"Stream completed — usage: {final_data['usage']}, "
                        f"finish: {finish_reason}, "
                        f"inputHash: {input_hash_hex[:16]}..., outputHash: {output_hash_hex[:16]}..."
                    )
                else:
                    logger.error(
                        "Provider usage missing model=%s provider=%s source=stream",
                        chat_request.model,
                        provider,
                    )

                yield f"data: {json.dumps(final_data)}\n\n"
                yield "data: [DONE]\n\n"

            except Exception as e:
                logger.error(f"Streaming error: {str(e)}", exc_info=True)
                error_payload = describe_exception(
                    e, fallback="Stream processing failed"
                )
                yield f"data: {json.dumps(error_payload)}\n\n"

        return Response(
            generate(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                **(moderation.headers() if moderation is not None else {}),
            },
        )

    except Exception as e:
        logger.error(f"Stream setup error: {str(e)}", exc_info=True)
        return error_response(e, fallback="Stream setup failed")


# ---------------------------------------------------------------------------
# Request parsing helpers
# ---------------------------------------------------------------------------


def _chat_request_to_dict(chat_request: CreateChatCompletionRequest) -> dict:
    """Serialize a CreateChatCompletionRequest to a canonical dict for hashing."""
    messages = []
    for msg in chat_request.messages:
        if isinstance(msg, ChatCompletionRequestSystemMessage):
            messages.append({"role": "system", "content": msg.content})
        elif isinstance(msg, ChatCompletionRequestUserMessage):
            messages.append(
                {
                    "role": "user",
                    "content": canonical_user_content(msg.content),
                }
            )
        elif isinstance(msg, ChatCompletionRequestAssistantMessage):
            m: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                m["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(m)
        elif isinstance(msg, ChatCompletionRequestToolMessage):
            messages.append(
                {
                    "role": "tool",
                    "content": msg.content,
                    "tool_call_id": msg.tool_call_id,
                }
            )
        elif isinstance(msg, ChatCompletionRequestFunctionMessage):
            messages.append(
                {"role": "function", "content": msg.content, "name": msg.name}
            )

    d: dict[str, Any] = {
        "model": chat_request.model,
        "messages": messages,
        "temperature": float(chat_request.temperature)
        if chat_request.temperature is not None
        else 0.0,
    }
    if chat_request.max_tokens is not None:
        d["max_tokens"] = chat_request.max_tokens
    if chat_request.stop:
        d["stop"] = chat_request.stop
    if chat_request.tools:
        d["tools"] = (
            chat_request.tools
            if isinstance(chat_request.tools, list)
            else list(chat_request.tools)
        )
    if chat_request.response_format:
        d["response_format"] = _normalize_response_format(chat_request.response_format)
    if chat_request.web_search:
        d["web_search"] = True
    if chat_request.aspect_ratio:
        d["aspect_ratio"] = chat_request.aspect_ratio
    if chat_request.resolution:
        d["resolution"] = chat_request.resolution
    if chat_request.reasoning_effort is not None:
        d["reasoning_effort"] = chat_request.reasoning_effort
    return d


def _parse_chat_request(chat_request_dict: dict) -> CreateChatCompletionRequest:
    messages = [_parse_message(msg) for msg in chat_request_dict.get("messages", [])]
    return CreateChatCompletionRequest(
        messages=messages,
        model=chat_request_dict.get("model"),
        frequency_penalty=chat_request_dict.get("frequency_penalty"),
        logit_bias=chat_request_dict.get("logit_bias"),
        max_tokens=chat_request_dict.get("max_tokens"),
        n=chat_request_dict.get("n"),
        presence_penalty=chat_request_dict.get("presence_penalty"),
        response_format=chat_request_dict.get("response_format"),
        seed=chat_request_dict.get("seed"),
        stop=chat_request_dict.get("stop"),
        stream=chat_request_dict.get("stream"),
        temperature=chat_request_dict.get("temperature"),
        top_p=chat_request_dict.get("top_p"),
        tools=chat_request_dict.get("tools"),
        tool_choice=chat_request_dict.get("tool_choice"),
        user=chat_request_dict.get("user"),
        web_search=chat_request_dict.get("web_search", False),
        aspect_ratio=chat_request_dict.get("aspect_ratio"),
        resolution=chat_request_dict.get("resolution"),
        reasoning_effort=chat_request_dict.get("reasoning_effort"),
    )


def _parse_message(message_dict: dict):
    role = message_dict.get("role")
    if role == "user":
        return ChatCompletionRequestUserMessage.from_dict(message_dict)
    elif role == "system":
        return ChatCompletionRequestSystemMessage.from_dict(message_dict)
    elif role == "assistant":
        return ChatCompletionRequestAssistantMessage.from_dict(message_dict)
    elif role == "tool":
        return ChatCompletionRequestToolMessage.from_dict(message_dict)
    elif role == "function":
        return ChatCompletionRequestFunctionMessage.from_dict(message_dict)
    else:
        raise ValueError(f"Unknown role: {role}")
