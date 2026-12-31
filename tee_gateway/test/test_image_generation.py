"""Tests for endpoint-based image generation (OpenAI gpt-image, xAI Grok,
ByteDance Seedream, ByteDance Seedance, Z.ai GLM-Image, Qwen Image via
WaveSpeed's async prediction API).

Unlike Gemini's inline-image chat models (see test_image_billing.py), these
models are served via a dedicated OpenAI-compatible ``/images/generations``
endpoint and billed a flat price per generated image. These tests pin:

  1. The request/response handling in ``generate_images`` (b64_json -> data URI,
     n clamping, hosted-URL fetch -> data URI, provider-specific payloads).
  2. The flat per-image billing in ``compute_session_cost``.

No network or API key required — the provider HTTP client is mocked, the URL
fetch is patched, and a stub price feed is injected.
"""

import unittest
from decimal import Decimal
from unittest.mock import MagicMock, patch

import httpx

from tee_gateway import image_generation, llm_backend
from tee_gateway.image_generation import generate_images
from tee_gateway.model_registry import get_model_config
from tee_gateway.price_feed import get_price_feed, set_price_feed
from tee_gateway.pricing import compute_session_cost

GROK_IMAGE = "grok-2-image"
SEEDREAM = "seedream-4.0"
SEEDREAM_5_LITE = "seedream-5.0-lite"
SEEDANCE = "seedance-4.5"
SEEDANCE_5 = "seedance-5.0"
SEEDREAM_5_5 = "seedream-5.5"
GLM_IMAGE = "glm-image"
GPT_IMAGE = "gpt-image-2"
QWEN_IMAGE = "qwen-image-3.0-pro"
QWEN_IMAGE_3_5 = "qwen-image-3.5"
KREA_3 = "krea-3"
MINIMAX_H3 = "minimax-h3-image"


def _mock_response(data: list[dict]) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"data": data}
    return resp


class TestGenerateImages(unittest.TestCase):
    """Request shaping and response parsing for the images endpoint."""

    def test_xai_hosted_url_becomes_data_uri(self):
        client = MagicMock()
        client.post.return_value = _mock_response([{"url": "https://x.ai/image.jpg"}])
        with (
            patch.object(llm_backend, "xai_http_client", client),
            patch.object(
                image_generation,
                "_fetch_url_as_data_uri",
                return_value="data:image/jpeg;base64,aGVsbG8=",
            ) as fetch,
        ):
            images, count = generate_images(GROK_IMAGE, "a red cube", n=2)

        self.assertEqual(count, 1)
        self.assertEqual(images, ["data:image/jpeg;base64,aGVsbG8="])
        fetch.assert_called_once_with("https://x.ai/image.jpg")

        # Verify the outgoing request shape.
        _, kwargs = client.post.call_args
        payload = kwargs["json"]
        self.assertEqual(payload["model"], get_model_config(GROK_IMAGE).api_name)
        self.assertEqual(payload["prompt"], "a red cube")
        self.assertEqual(payload["n"], 2)
        self.assertEqual(payload["response_format"], "url")

    def test_hosted_url_is_fetched_and_inlined(self):
        # Providers that return a hosted URL instead of inline bytes are fetched
        # into the enclave so the client always receives a data: URI.
        client = MagicMock()
        client.post.return_value = _mock_response([{"url": "https://img/1.jpg"}])
        with (
            patch.object(llm_backend, "bytedance_http_client", client),
            patch.object(
                image_generation,
                "_fetch_url_as_data_uri",
                return_value="data:image/jpeg;base64,RkVUQ0hFRA==",
            ) as fetch,
        ):
            images, count = generate_images(SEEDREAM, "a blue sphere", n=1)

        self.assertEqual(count, 1)
        self.assertEqual(images, ["data:image/jpeg;base64,RkVUQ0hFRA=="])
        fetch.assert_called_once_with("https://img/1.jpg")

    def test_zai_glm_image_uses_documented_payload_and_fetches_url(self):
        client = MagicMock()
        client.post.return_value = _mock_response([{"url": "https://z.ai/img.png"}])
        with (
            patch.object(llm_backend, "zai_http_client", client),
            patch.object(
                image_generation,
                "_fetch_url_as_data_uri",
                return_value="data:image/png;base64,RkVUQ0hFRA==",
            ),
        ):
            images, count = generate_images(GLM_IMAGE, "a poster", n=3)

        self.assertEqual(count, 1)
        self.assertEqual(images, ["data:image/png;base64,RkVUQ0hFRA=="])

        _, kwargs = client.post.call_args
        payload = kwargs["json"]
        self.assertEqual(payload["model"], "glm-image")
        self.assertEqual(payload["prompt"], "a poster")
        self.assertNotIn("size", payload)
        self.assertNotIn("n", payload)
        self.assertNotIn("response_format", payload)

    def test_openai_gpt_image_defaults_size_to_auto_and_pins_quality(self):
        # gpt-image models always return base64 and reject `response_format`, so
        # the field must be omitted. Quality stays pinned while size is absent
        # on the automatic path. The shared openai_http_client is reused
        # (base_url ends in /v1, so this lands on /v1/images/generations).
        client = MagicMock()
        client.post.return_value = _mock_response([{"b64_json": "aGVsbG8="}])
        with patch.object(llm_backend, "openai_http_client", client):
            images, count = generate_images(GPT_IMAGE, "a red cube", n=1)

        self.assertEqual(count, 1)
        self.assertEqual(images, ["data:image/jpeg;base64,aGVsbG8="])

        payload = client.post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], get_model_config(GPT_IMAGE).api_name)
        self.assertEqual(payload["prompt"], "a red cube")
        self.assertEqual(payload["n"], 1)
        self.assertNotIn("size", payload)
        self.assertEqual(payload["quality"], "medium")
        self.assertNotIn("response_format", payload)

    def test_gpt_image_translates_aspect_ratio_to_supported_size(self):
        client = MagicMock()
        client.post.return_value = _mock_response([{"b64_json": "aGVsbG8="}])
        with patch.object(llm_backend, "openai_http_client", client):
            generate_images(GPT_IMAGE, "a landscape", aspect_ratio="3:2")

        payload = client.post.call_args.kwargs["json"]
        self.assertEqual(payload["size"], "1536x1024")
        self.assertEqual(payload["quality"], "medium")

    def test_grok_forwards_aspect_ratio_and_auto_omits_it(self):
        client = MagicMock()
        client.post.return_value = _mock_response([])
        with patch.object(llm_backend, "xai_http_client", client):
            generate_images(GROK_IMAGE, "a banner", aspect_ratio="21:9")
            selected = client.post.call_args.kwargs["json"]
            generate_images(GROK_IMAGE, "surprise me", aspect_ratio="auto")
            automatic = client.post.call_args.kwargs["json"]

        self.assertEqual(selected["aspect_ratio"], "21:9")
        self.assertNotIn("aspect_ratio", automatic)

    def test_invalid_aspect_ratio_is_rejected_before_provider_call(self):
        client = MagicMock()
        with patch.object(llm_backend, "openai_http_client", client):
            with self.assertRaisesRegex(ValueError, "Unsupported aspect_ratio"):
                generate_images(GPT_IMAGE, "a banner", aspect_ratio="7:3")
        client.post.assert_not_called()

    def test_gemini_aspect_ratio_uses_image_config_shape(self):
        cfg = get_model_config("gemini-3.1-flash-image")
        self.assertEqual(
            image_generation.aspect_ratio_params(cfg, "16:9"),
            {"aspect_ratio": "16:9"},
        )

    def test_seedance_uses_url_format_and_extra_params(self):
        client = MagicMock()
        client.post.return_value = _mock_response([{"url": "https://cdn/img.jpg"}])
        with (
            patch.object(llm_backend, "bytedance_http_client", client),
            patch.object(
                image_generation,
                "_fetch_url_as_data_uri",
                return_value="data:image/jpeg;base64,RkVUQ0hFRA==",
            ),
        ):
            images, count = generate_images(SEEDANCE, "a black hole", n=1)

        self.assertEqual(count, 1)
        self.assertEqual(images, ["data:image/jpeg;base64,RkVUQ0hFRA=="])

        _, kwargs = client.post.call_args
        payload = kwargs["json"]
        self.assertEqual(payload["model"], get_model_config(SEEDANCE).api_name)
        self.assertEqual(payload["prompt"], "a black hole")
        self.assertEqual(payload["response_format"], "url")
        self.assertEqual(payload["sequential_image_generation"], "disabled")
        self.assertFalse(payload["watermark"])
        self.assertEqual(payload["size"], "2K")
        self.assertFalse(payload["stream"])
        self.assertNotIn("n", payload)

    def test_seedream_5_lite_uses_ep_deployment_params(self):
        # Seedream 5.0 Lite is an ep- deployment endpoint and must use the same
        # URL/no-n/seedance-style payload as Seedance — a regression guard, since
        # this used to be auto-detected from the "ep-" api_name prefix and is now
        # driven by explicit registry fields.
        client = MagicMock()
        client.post.return_value = _mock_response([{"url": "https://cdn/img.jpg"}])
        with (
            patch.object(llm_backend, "bytedance_http_client", client),
            patch.object(
                image_generation,
                "_fetch_url_as_data_uri",
                return_value="data:image/jpeg;base64,RkVUQ0hFRA==",
            ),
        ):
            images, count = generate_images(SEEDREAM_5_LITE, "a koi pond", n=1)

        self.assertEqual(images, ["data:image/jpeg;base64,RkVUQ0hFRA=="])
        payload = client.post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], get_model_config(SEEDREAM_5_LITE).api_name)
        self.assertEqual(payload["response_format"], "url")
        self.assertEqual(payload["sequential_image_generation"], "disabled")
        self.assertFalse(payload["watermark"])
        self.assertEqual(payload["size"], "2K")
        self.assertFalse(payload["stream"])
        self.assertNotIn("n", payload)

    def test_seedance_5_omits_sequential_image_generation(self):
        # The Seedance 5.0 deployment endpoint rejects sequential_image_generation
        # with HTTP 400 ("not supported by the current model"), so its payload is
        # the shared ep- shape minus that field.
        client = MagicMock()
        client.post.return_value = _mock_response([{"url": "https://cdn/img.jpg"}])
        with (
            patch.object(llm_backend, "bytedance_http_client", client),
            patch.object(
                image_generation,
                "_fetch_url_as_data_uri",
                return_value="data:image/jpeg;base64,RkVUQ0hFRA==",
            ),
        ):
            images, count = generate_images(SEEDANCE_5, "a black hole", n=1)

        self.assertEqual(count, 1)
        self.assertEqual(images, ["data:image/jpeg;base64,RkVUQ0hFRA=="])
        payload = client.post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], get_model_config(SEEDANCE_5).api_name)
        self.assertEqual(payload["response_format"], "url")
        self.assertNotIn("sequential_image_generation", payload)
        self.assertFalse(payload["watermark"])
        # No resolution => the default tier, which is the cheaper 1.5K one.
        self.assertEqual(payload["size"], "1.5K")
        self.assertFalse(payload["stream"])
        self.assertNotIn("n", payload)

    def _seedance_5_payload(self, **kwargs) -> dict:
        client = MagicMock()
        client.post.return_value = _mock_response([{"url": "https://cdn/img.jpg"}])
        with (
            patch.object(llm_backend, "bytedance_http_client", client),
            patch.object(
                image_generation,
                "_fetch_url_as_data_uri",
                return_value="data:image/jpeg;base64,RkVUQ0hFRA==",
            ),
        ):
            generate_images(SEEDANCE_5, "a black hole", n=1, **kwargs)
        return client.post.call_args.kwargs["json"]

    def test_seedance_5_resolution_selects_the_tier_keyword(self):
        # The tier keyword is what ModelArk prices by: 1.5K lands under its
        # 2.61 MP line, 2K (what every request used to send) above it.
        self.assertEqual(self._seedance_5_payload(resolution="2K")["size"], "2K")
        self.assertEqual(self._seedance_5_payload(resolution="1.5K")["size"], "1.5K")
        self.assertEqual(self._seedance_5_payload(resolution="")["size"], "1.5K")

    def test_seedance_5_ratio_resolves_through_the_selected_tier(self):
        # Same public ratio, different pixel size per tier — the explicit WxH
        # replaces the keyword, so the request never carries both.
        default = self._seedance_5_payload(aspect_ratio="16:9")
        high = self._seedance_5_payload(aspect_ratio="16:9", resolution="2K")
        self.assertEqual(default["size"], "2048x1152")
        self.assertEqual(high["size"], "2560x1440")

    def test_seedream_5_5_payload_omits_fields_the_api_rejects(self):
        # ModelArk's image API: Seedream 5.5 does not support
        # sequential_image_generation or streaming output, so neither is sent.
        client = MagicMock()
        client.post.return_value = _mock_response([{"url": "https://cdn/img.jpg"}])
        with (
            patch.object(llm_backend, "bytedance_http_client", client),
            patch.object(
                image_generation,
                "_fetch_url_as_data_uri",
                return_value="data:image/jpeg;base64,RkVUQ0hFRA==",
            ),
        ):
            images, count = generate_images(SEEDREAM_5_5, "a black hole", n=1)
            generate_images(
                SEEDREAM_5_5, "a black hole", aspect_ratio="16:9", resolution="2K"
            )

        self.assertEqual(count, 1)
        self.assertEqual(images, ["data:image/jpeg;base64,RkVUQ0hFRA=="])
        default, high = (c.kwargs["json"] for c in client.post.call_args_list)
        self.assertEqual(default["model"], "ep-20261209011115-zkd28")
        self.assertEqual(default["response_format"], "url")
        self.assertFalse(default["watermark"])
        self.assertEqual(default["size"], "1.5K")
        for field in ("sequential_image_generation", "stream", "n"):
            self.assertNotIn(field, default)
        self.assertEqual(high["size"], "2560x1440")

    def test_invalid_resolution_is_rejected_before_provider_call(self):
        client = MagicMock()
        with patch.object(llm_backend, "bytedance_http_client", client):
            with self.assertRaisesRegex(ValueError, "Unsupported resolution"):
                generate_images(SEEDANCE_5, "a black hole", resolution="4K")
            # A single-resolution model refuses the field rather than ignoring
            # it: it names a price tier, and silently running at another one
            # would bill something other than what the client was quoted.
            with self.assertRaisesRegex(ValueError, "single output resolution"):
                generate_images(SEEDREAM, "a black hole", resolution="2K")
        client.post.assert_not_called()

    def test_seedance_forwards_single_reference_image(self):
        client = MagicMock()
        client.post.return_value = _mock_response([{"url": "https://cdn/edited.jpg"}])
        with (
            patch.object(llm_backend, "bytedance_http_client", client),
            patch.object(
                image_generation,
                "_fetch_url_as_data_uri",
                return_value="data:image/jpeg;base64,RkVUQ0hFRA==",
            ),
        ):
            generate_images(
                SEEDANCE,
                "add a hat",
                n=1,
                reference_images=["https://cdn/original.jpg"],
            )

        payload = client.post.call_args.kwargs["json"]
        # A single reference is sent as a bare string (Seedream/Seedance accept
        # either a string or an array for the `image` field).
        self.assertEqual(payload["image"], "https://cdn/original.jpg")

    def test_seedream_forwards_multiple_reference_images_as_array(self):
        client = MagicMock()
        client.post.return_value = _mock_response([{"b64_json": "x"}])
        refs = ["data:image/png;base64,AAA", "https://cdn/b.jpg"]
        with patch.object(llm_backend, "bytedance_http_client", client):
            generate_images(SEEDREAM, "fuse these", n=1, reference_images=refs)

        payload = client.post.call_args.kwargs["json"]
        self.assertEqual(payload["image"], refs)

    def test_reference_images_clamped_to_ten(self):
        client = MagicMock()
        client.post.return_value = _mock_response([{"b64_json": "x"}])
        refs = [f"https://cdn/{i}.jpg" for i in range(15)]
        with patch.object(llm_backend, "bytedance_http_client", client):
            generate_images(SEEDREAM, "p", n=1, reference_images=refs)

        payload = client.post.call_args.kwargs["json"]
        self.assertEqual(len(payload["image"]), 10)

    def test_gpt_image_edits_uploads_references_as_multipart(self):
        # gpt-image reference edits go to /images/edits as multipart image[]
        # file uploads (not the JSON generations path), with n/size/quality as
        # form fields and no response_format (gpt-image rejects it).
        client = MagicMock()
        client.post.return_value = _mock_response([{"b64_json": "aGVsbG8="}])
        refs = [
            "data:image/png;base64,QUJD",  # "ABC"
            "data:image/jpeg;base64,REVG",  # "DEF"
        ]
        with patch.object(llm_backend, "openai_http_client", client):
            images, count = generate_images(
                GPT_IMAGE, "add the logo to the photo", n=1, reference_images=refs
            )

        self.assertEqual(count, 1)
        self.assertEqual(images, ["data:image/jpeg;base64,aGVsbG8="])

        args, kwargs = client.post.call_args
        self.assertEqual(args[0], "/images/edits")
        # No JSON body on the multipart path.
        self.assertNotIn("json", kwargs)
        form = kwargs["data"]
        self.assertEqual(form["model"], get_model_config(GPT_IMAGE).api_name)
        self.assertEqual(form["prompt"], "add the logo to the photo")
        self.assertEqual(form["n"], "1")
        self.assertNotIn("size", form)
        self.assertEqual(form["quality"], "medium")
        self.assertNotIn("response_format", form)
        # Both references are uploaded under the repeated image[] field, decoded
        # back to their raw bytes with a mime-appropriate filename.
        uploads = kwargs["files"]
        self.assertEqual([field for field, _ in uploads], ["image[]", "image[]"])
        self.assertEqual(uploads[0][1][0], "image_0.png")
        self.assertEqual(uploads[0][1][1], b"ABC")
        self.assertEqual(uploads[0][1][2], "image/png")
        self.assertEqual(uploads[1][1][0], "image_1.jpg")
        self.assertEqual(uploads[1][1][1], b"DEF")

    def test_gpt_image_edit_translates_aspect_ratio_to_form_size(self):
        client = MagicMock()
        client.post.return_value = _mock_response([{"b64_json": "aGVsbG8="}])
        refs = ["data:image/png;base64,QUJD"]
        with patch.object(llm_backend, "openai_http_client", client):
            generate_images(
                GPT_IMAGE,
                "make it portrait",
                reference_images=refs,
                aspect_ratio="2:3",
            )

        self.assertEqual(client.post.call_args.kwargs["data"]["size"], "1024x1536")

    def test_gpt_image_without_references_uses_generations(self):
        # No references -> plain text-to-image on the JSON generations endpoint.
        client = MagicMock()
        client.post.return_value = _mock_response([{"b64_json": "aGVsbG8="}])
        with patch.object(llm_backend, "openai_http_client", client):
            generate_images(GPT_IMAGE, "a red cube", n=1)

        args, kwargs = client.post.call_args
        self.assertEqual(args[0], "/images/generations")
        self.assertIn("json", kwargs)
        self.assertNotIn("files", kwargs)
        self.assertNotIn("image", kwargs["json"])

    def test_gpt_image_non_inline_references_fall_back_to_generation(self):
        # A plain URL reference can't be uploaded (we won't dereference client
        # URLs in the enclave); with nothing uploadable, fall back to a plain
        # generation rather than sending an empty edit request.
        client = MagicMock()
        client.post.return_value = _mock_response([{"b64_json": "aGVsbG8="}])
        with patch.object(llm_backend, "openai_http_client", client):
            generate_images(GPT_IMAGE, "p", n=1, reference_images=["https://cdn/x.jpg"])

        args, kwargs = client.post.call_args
        self.assertEqual(args[0], "/images/generations")
        self.assertNotIn("files", kwargs)
        self.assertNotIn("image", kwargs["json"])

    def test_reference_images_ignored_for_non_bytedance(self):
        # xAI/Z.ai text-to-image endpoints don't support image edit; the `image`
        # field must not leak into their payloads.
        client = MagicMock()
        client.post.return_value = _mock_response([{"b64_json": "x"}])
        with patch.object(llm_backend, "xai_http_client", client):
            generate_images(
                GROK_IMAGE, "p", n=1, reference_images=["https://cdn/x.jpg"]
            )
        self.assertNotIn("image", client.post.call_args.kwargs["json"])

    def test_n_is_clamped_to_provider_range(self):
        client = MagicMock()
        client.post.return_value = _mock_response([{"b64_json": "x"}])
        with patch.object(llm_backend, "xai_http_client", client):
            generate_images(GROK_IMAGE, "p", n=999)
        self.assertEqual(client.post.call_args.kwargs["json"]["n"], 10)

        with patch.object(llm_backend, "xai_http_client", client):
            generate_images(GROK_IMAGE, "p", n=0)
        self.assertEqual(client.post.call_args.kwargs["json"]["n"], 1)

    def test_uninitialized_client_raises(self):
        with patch.object(llm_backend, "xai_http_client", None):
            with self.assertRaises(RuntimeError):
                generate_images(GROK_IMAGE, "p", n=1)


_WS_BASE = "https://api.wavespeed.ai/api/v3"
_WS_PREDICTION = "pred_abc123"
_WS_RESULT_PATH = f"/predictions/{_WS_PREDICTION}/result"
_WS_OUTPUT = "https://cdn.wavespeed.ai/outputs/out.png"


def _ws_response(data: dict, *, status: int = 200, code: int = 200) -> httpx.Response:
    return httpx.Response(
        status,
        json={"code": code, "message": "success", "data": data},
        request=httpx.Request("POST", _WS_BASE),
    )


def _ws_prediction(status: str, **extra) -> httpx.Response:
    return _ws_response({"id": _WS_PREDICTION, "status": status, **extra})


class _WaveSpeedClient:
    """Fake WaveSpeed API client: records posts, replays result polls."""

    def __init__(self, polls: list, submit: httpx.Response | None = None):
        self.posts: list[tuple[str, dict]] = []
        self.gets: list[str] = []
        self._polls = list(polls)
        self._submit = submit or _ws_prediction("created")

    def post(self, path, json=None):
        self.posts.append((path, json))
        if path == "/media/uploads":
            n = sum(1 for p, _ in self.posts if p == "/media/uploads")
            return _ws_response(
                {
                    "download_url": f"https://cdn.wavespeed.ai/media/ref{n}.png",
                    "upload": {
                        "method": "PUT",
                        "url": f"https://storage.example/signed/{n}",
                        "headers": {"Content-Type": json["content_type"]},
                    },
                }
            )
        if path == "/predictions/delete":
            return _ws_response({"deleted_count": 1, "deleted_ids": json["ids"]})
        return self._submit

    def get(self, path):
        self.gets.append(path)
        item = self._polls.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def submitted(self) -> tuple[str, dict]:
        return next(
            (path, body)
            for path, body in self.posts
            if path not in ("/media/uploads", "/predictions/delete")
        )


class TestWaveSpeedImageGeneration(unittest.TestCase):
    """Qwen Image 3.0 Pro through WaveSpeed: submit, poll, fetch, delete."""

    def setUp(self):
        sleep = patch.object(image_generation.time, "sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)
        fetch = patch.object(
            image_generation,
            "_fetch_url_as_data_uri",
            return_value="data:image/png;base64,RkVUQ0hFRA==",
        )
        self.fetch = fetch.start()
        self.addCleanup(fetch.stop)
        self.uploader = MagicMock()
        self.uploader.request.return_value = httpx.Response(200)
        uploader = patch.object(
            image_generation, "_wavespeed_upload_client", self.uploader
        )
        uploader.start()
        self.addCleanup(uploader.stop)

    def _run(self, client: _WaveSpeedClient, **kwargs):
        with patch.object(llm_backend, "wavespeed_http_client", client):
            return generate_images(QWEN_IMAGE, "a lighthouse at dusk", **kwargs)

    def test_text_to_image_submits_polls_fetches_and_deletes(self):
        client = _WaveSpeedClient(
            [
                _ws_prediction("processing"),
                _ws_prediction("completed", outputs=[_WS_OUTPUT]),
            ]
        )
        images, count = self._run(client, n=4)

        self.assertEqual((images, count), (["data:image/png;base64,RkVUQ0hFRA=="], 1))
        path, body = client.submitted()
        self.assertEqual(path, "/alibaba/qwen-image-3.0-pro/text-to-image")
        # One image per prediction: WaveSpeed has no `n`, and the default
        # (1k) tier is always sent so the billed tier is never left implicit.
        # Prompt expansion is off on every request.
        self.assertEqual(
            body,
            {
                "prompt": "a lighthouse at dusk",
                "resolution": "1k",
                "enable_prompt_expansion": False,
            },
        )
        self.assertEqual(client.gets, [_WS_RESULT_PATH, _WS_RESULT_PATH])
        self.fetch.assert_called_once_with(_WS_OUTPUT)
        self.assertIn(("/predictions/delete", {"ids": [_WS_PREDICTION]}), client.posts)
        # WaveSpeed asks for no more than one poll every 2 seconds.
        for call in self.sleep.call_args_list:
            self.assertGreaterEqual(call.args[0], 2.0)

    def test_resolution_and_aspect_ratio_pass_through(self):
        client = _WaveSpeedClient([_ws_prediction("completed", outputs=[_WS_OUTPUT])])
        self._run(client, aspect_ratio="9:21", resolution="2K")
        _, body = client.submitted()
        self.assertEqual(body["resolution"], "2k")
        self.assertEqual(body["aspect_ratio"], "9:21")

    def test_unsupported_ratio_and_resolution_are_rejected_before_submit(self):
        client = _WaveSpeedClient([])
        with self.assertRaisesRegex(ValueError, "Unsupported aspect_ratio"):
            self._run(client, aspect_ratio="7:3")
        with self.assertRaisesRegex(ValueError, "Unsupported resolution"):
            self._run(client, resolution="4K")
        self.assertEqual(client.posts, [])

    def test_krea_3_sends_berry_at_medium_reasoning(self):
        client = _WaveSpeedClient([_ws_prediction("completed", outputs=[_WS_OUTPUT])])
        with patch.object(llm_backend, "wavespeed_http_client", client):
            generate_images(KREA_3, "a lighthouse at dusk")
        path, body = client.submitted()
        self.assertEqual(path, "/krea/v3/text-to-image")
        # The 1K default sends no size, which WaveSpeed bills as 1024*1024.
        self.assertEqual(
            body,
            {
                "prompt": "a lighthouse at dusk",
                "model": "berry",
                "reasoning_level": "medium",
            },
        )

    def test_krea_3_ratio_and_tier_select_the_size(self):
        cases = [
            ({"aspect_ratio": "16:9"}, "1360*768"),
            ({"resolution": "2K"}, "2048*2048"),
            ({"aspect_ratio": "16:9", "resolution": "2K"}, "2720*1536"),
        ]
        for kwargs, size in cases:
            with self.subTest(**kwargs):
                client = _WaveSpeedClient(
                    [_ws_prediction("completed", outputs=[_WS_OUTPUT])]
                )
                with patch.object(llm_backend, "wavespeed_http_client", client):
                    generate_images(KREA_3, "p", **kwargs)
                _, body = client.submitted()
                self.assertEqual(body["size"], size)
                self.assertNotIn("aspect_ratio", body)

    def test_minimax_h3_defaults_to_2k_png_on_minimax_endpoint(self):
        client = _WaveSpeedClient([_ws_prediction("completed", outputs=[_WS_OUTPUT])])
        with patch.object(llm_backend, "wavespeed_http_client", client):
            generate_images(MINIMAX_H3, "a lighthouse at dusk", aspect_ratio="2:3")
        path, body = client.submitted()
        self.assertEqual(path, "/minimax/h3-image/text-to-image")
        self.assertEqual(
            body,
            {
                "prompt": "a lighthouse at dusk",
                "output_format": "png",
                "resolution": "2k",
                "aspect_ratio": "2:3",
            },
        )

    def test_minimax_h3_resolution_tier_is_sent(self):
        for tier, sent in (("1K", "1k"), ("2K", "2k"), ("4K", "4k")):
            with self.subTest(tier=tier):
                client = _WaveSpeedClient(
                    [_ws_prediction("completed", outputs=[_WS_OUTPUT])]
                )
                with patch.object(llm_backend, "wavespeed_http_client", client):
                    generate_images(MINIMAX_H3, "p", resolution=tier)
                _, body = client.submitted()
                self.assertEqual(body["resolution"], sent)

    def test_minimax_h3_edit_uses_the_edit_model(self):
        client = _WaveSpeedClient([_ws_prediction("completed", outputs=[_WS_OUTPUT])])
        with patch.object(llm_backend, "wavespeed_http_client", client):
            generate_images(
                MINIMAX_H3, "p", reference_images=["https://example.com/photo.jpg"]
            )
        path, body = client.submitted()
        self.assertEqual(path, "/minimax/h3-image/edit")
        self.assertEqual(body["images"], ["https://example.com/photo.jpg"])
        self.assertEqual(body["resolution"], "2k")
        # No ratio picked: WaveSpeed derives it from the references.
        self.assertNotIn("aspect_ratio", body)

    def test_minimax_h3_rejects_an_unknown_resolution(self):
        client = _WaveSpeedClient([])
        with patch.object(llm_backend, "wavespeed_http_client", client):
            with self.assertRaisesRegex(ValueError, "Unsupported resolution"):
                generate_images(MINIMAX_H3, "p", resolution="8K")
        self.assertEqual(client.posts, [])

    def test_krea_3_edit_uses_the_edit_model_and_keeps_framing(self):
        client = _WaveSpeedClient([_ws_prediction("completed", outputs=[_WS_OUTPUT])])
        with patch.object(llm_backend, "wavespeed_http_client", client):
            generate_images(
                KREA_3, "p", reference_images=["https://example.com/photo.jpg"]
            )
        path, body = client.submitted()
        self.assertEqual(path, "/krea/v3/edit")
        self.assertEqual(body["images"], ["https://example.com/photo.jpg"])
        # No size at 1K, so the edit keeps the reference's framing.
        self.assertNotIn("size", body)

    def test_edit_uploads_inline_references_and_uses_the_edit_model(self):
        client = _WaveSpeedClient([_ws_prediction("completed", outputs=[_WS_OUTPUT])])
        refs = [
            "data:image/png;base64,iVBORw0KGgo=",
            "https://example.com/photo.jpg",
            "data:image/jpeg;base64,/9j/4AAQ",
            "https://example.com/fourth.jpg",  # over WaveSpeed's 3-image cap
        ]
        self._run(client, reference_images=refs)

        path, body = client.submitted()
        self.assertEqual(path, "/alibaba/qwen-image-3.0-pro/edit")
        # Inline references go up through the upload ticket; a plain URL is
        # handed to WaveSpeed as-is; the fourth is dropped.
        self.assertEqual(
            body["images"],
            [
                "https://cdn.wavespeed.ai/media/ref1.png",
                "https://example.com/photo.jpg",
                "https://cdn.wavespeed.ai/media/ref2.png",
            ],
        )
        # No ratio picked: the edit keeps the first reference's shape.
        self.assertNotIn("aspect_ratio", body)
        # Edits carry the same fixed params as text-to-image.
        self.assertIs(body["enable_prompt_expansion"], False)
        uploads = [b for p, b in client.posts if p == "/media/uploads"]
        self.assertEqual(
            uploads,
            [
                {"filename": "image_0.png", "size": 8, "content_type": "image/png"},
                {"filename": "image_2.jpg", "size": 6, "content_type": "image/jpeg"},
            ],
        )
        # The bytes go to the signed URL on the keyless client, never with
        # the API key.
        method, url = self.uploader.request.call_args_list[0].args
        kwargs = self.uploader.request.call_args_list[0].kwargs
        self.assertEqual((method, url), ("PUT", "https://storage.example/signed/1"))
        self.assertEqual(kwargs["headers"], {"Content-Type": "image/png"})
        self.assertNotIn("Authorization", kwargs["headers"])

    def test_failed_upload_does_not_leak_the_signed_url(self):
        self.uploader.request.return_value = httpx.Response(403)
        client = _WaveSpeedClient([])
        with self.assertRaises(image_generation.ProviderTaskError) as ctx:
            self._run(client, reference_images=["data:image/png;base64,iVBORw0KGgo="])
        self.assertNotIn("storage.example", str(ctx.exception))

    def test_failed_prediction_is_a_provider_error_and_still_deleted(self):
        from tee_gateway.errors import describe_exception, http_status_for

        client = _WaveSpeedClient(
            [_ws_prediction("failed", error="content policy violation")]
        )
        with self.assertRaisesRegex(
            image_generation.ProviderTaskError, "failed: content policy violation"
        ) as ctx:
            self._run(client)
        self.assertEqual(describe_exception(ctx.exception)["source"], "provider")
        self.assertEqual(http_status_for(ctx.exception), 502)
        self.assertIn(("/predictions/delete", {"ids": [_WS_PREDICTION]}), client.posts)

    def test_prediction_past_the_deadline_is_a_provider_timeout(self):
        from tee_gateway.errors import http_status_for

        client = _WaveSpeedClient([_ws_prediction("processing")] * 3)
        with patch.object(image_generation, "_WAVESPEED_DEADLINE_SECONDS", 0.0):
            with self.assertRaises(httpx.TimeoutException) as ctx:
                self._run(client)
        self.assertEqual(http_status_for(ctx.exception), 504)
        self.fetch.assert_not_called()

    def test_transient_poll_errors_are_retried(self):
        client = _WaveSpeedClient(
            [
                httpx.ConnectError("reset"),
                _ws_prediction("processing"),
                httpx.ReadTimeout("slow"),
                _ws_prediction("completed", outputs=[_WS_OUTPUT]),
            ]
        )
        _, count = self._run(client)
        self.assertEqual(count, 1)

    def test_persistent_poll_errors_give_up(self):
        client = _WaveSpeedClient([httpx.ConnectError("reset")] * 3)
        with self.assertRaises(httpx.ConnectError):
            self._run(client)
        self.assertEqual(len(client.gets), 3)

    def test_error_code_in_body_is_raised(self):
        client = _WaveSpeedClient([], submit=_ws_response({}, code=400, status=200))
        with self.assertRaisesRegex(image_generation.ProviderTaskError, "error 400"):
            self._run(client)

    def test_undecodable_inline_reference_is_not_forwarded_or_billed(self):
        cfg = get_model_config(QWEN_IMAGE)
        refs = ["data:image/png;base64,***", "https://example.com/a.jpg"]
        self.assertEqual(
            image_generation._forwarded_references(cfg, refs),
            ["https://example.com/a.jpg"],
        )

    def test_uninitialized_client_raises(self):
        with patch.object(llm_backend, "wavespeed_http_client", None):
            with self.assertRaises(RuntimeError):
                generate_images(QWEN_IMAGE, "p")


class TestProviderErrorDetail(unittest.TestCase):
    """Provider error bodies must surface in the raised error message.

    httpx's default HTTPStatusError message is just the status and URL, which
    hides the provider's stated rejection reason (invalid parameter, prompt
    limit, content filter, …) — the only way to diagnose a 400 like ARK's
    /images/generations rejections.
    """

    @staticmethod
    def _response(status: int, *, content: bytes = b"", json_body=None):
        import httpx

        request = httpx.Request(
            "POST", "https://ark.ap-southeast.bytepluses.com/api/v3/images/generations"
        )
        if json_body is not None:
            return httpx.Response(status, json=json_body, request=request)
        return httpx.Response(status, content=content, request=request)

    def test_generate_images_surfaces_provider_error_body(self):
        import httpx

        body = {
            "error": {
                "code": "InvalidParameter",
                "message": "The request parameter `prompt` exceeds the limit.",
            }
        }
        client = MagicMock()
        client.post.return_value = self._response(400, json_body=body)
        with patch.object(llm_backend, "bytedance_http_client", client):
            with self.assertRaises(httpx.HTTPStatusError) as ctx:
                generate_images(SEEDREAM_5_LITE, "p", n=1)

        msg = str(ctx.exception)
        self.assertIn("400", msg)
        self.assertIn("InvalidParameter", msg)
        self.assertIn("exceeds the limit", msg)
        # The MDN-link footer from httpx's default message is dropped.
        self.assertNotIn("developer.mozilla.org", msg)

    def test_detail_falls_back_to_raw_body_for_non_json(self):
        detail = image_generation._provider_error_detail(
            self._response(400, content=b"plain text failure")
        )
        self.assertEqual(detail, "plain text failure")

    def test_detail_handles_string_error_field(self):
        detail = image_generation._provider_error_detail(
            self._response(400, json_body={"error": "quota exhausted"})
        )
        self.assertEqual(detail, "quota exhausted")

    def test_detail_handles_empty_body(self):
        detail = image_generation._provider_error_detail(self._response(400))
        self.assertEqual(detail, "(empty response body)")

    def test_detail_is_truncated(self):
        detail = image_generation._provider_error_detail(
            self._response(400, content=b"x" * 10_000)
        )
        self.assertEqual(len(detail), image_generation._MAX_ERROR_DETAIL_CHARS)

    def test_url_fetch_surfaces_error_body(self):
        import httpx

        resp = self._response(403, content=b"Access denied by CDN policy")
        ctx_mgr = MagicMock()
        ctx_mgr.__enter__.return_value = resp
        ctx_mgr.__exit__.return_value = False
        client = MagicMock()
        client.stream.return_value = ctx_mgr
        with patch.object(image_generation, "_image_fetch_client", client):
            with self.assertRaises(httpx.HTTPStatusError) as ctx:
                image_generation._fetch_url_as_data_uri("https://cdn/x.png")

        self.assertIn("Access denied by CDN policy", str(ctx.exception))


def _mock_stream_client(headers: dict, chunks: list[bytes]) -> MagicMock:
    """A fake httpx client whose .stream(...) yields a response with these bytes."""
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.headers = headers
    resp.iter_bytes.return_value = chunks
    ctx = MagicMock()
    ctx.__enter__.return_value = resp
    ctx.__exit__.return_value = False
    client = MagicMock()
    client.stream.return_value = ctx
    return client


def _mock_stream_context(response) -> MagicMock:
    context = MagicMock()
    context.__enter__.return_value = response
    context.__exit__.return_value = False
    return context


class TestFetchUrlAsDataUri(unittest.TestCase):
    """The hosted-URL fetch that inlines provider images into the enclave."""

    def test_encodes_bytes_with_content_type(self):
        client = _mock_stream_client(
            {"content-type": "image/png; charset=binary"}, [b"hel", b"lo"]
        )
        with patch.object(image_generation, "_image_fetch_client", client):
            uri = image_generation._fetch_url_as_data_uri("https://cdn/x.png")

        # base64("hello") == "aGVsbG8=", mime taken from content-type (params dropped)
        self.assertEqual(uri, "data:image/png;base64,aGVsbG8=")
        client.stream.assert_called_once_with("GET", "https://cdn/x.png")

    def test_defaults_mime_when_header_missing(self):
        client = _mock_stream_client({}, [b"hello"])
        with patch.object(image_generation, "_image_fetch_client", client):
            uri = image_generation._fetch_url_as_data_uri("https://cdn/x")

        self.assertEqual(uri, "data:image/jpeg;base64,aGVsbG8=")

    def test_retries_404_until_provider_image_is_available(self):
        request = httpx.Request("GET", "https://cdn/x.png")
        not_found = httpx.Response(
            404,
            json={"RetCode": -148654, "ErrMsg": "file not exist"},
            request=request,
        )
        available = MagicMock()
        available.raise_for_status.return_value = None
        available.headers = {"content-type": "image/png"}
        available.iter_bytes.return_value = [b"hello"]

        client = MagicMock()
        client.stream.side_effect = [
            _mock_stream_context(not_found),
            _mock_stream_context(available),
        ]
        with (
            patch.object(image_generation, "_image_fetch_client", client),
            patch.object(image_generation.time, "sleep") as sleep,
        ):
            uri = image_generation._fetch_url_as_data_uri("https://cdn/x.png")

        self.assertEqual(uri, "data:image/png;base64,aGVsbG8=")
        self.assertEqual(client.stream.call_count, 2)
        sleep.assert_called_once_with(1.0)

    def test_persistent_404_stops_after_bounded_retries(self):
        request = httpx.Request("GET", "https://cdn/x.png")
        retry_delays = image_generation._FETCH_RETRY_DELAYS_SECONDS
        attempts = 1 + len(retry_delays)
        responses = [
            httpx.Response(
                404,
                json={"RetCode": -148654, "ErrMsg": "file not exist"},
                request=request,
            )
            for _ in range(attempts)
        ]
        client = MagicMock()
        client.stream.side_effect = [
            _mock_stream_context(response) for response in responses
        ]
        with (
            patch.object(image_generation, "_image_fetch_client", client),
            patch.object(image_generation.time, "sleep") as sleep,
        ):
            with self.assertRaises(httpx.HTTPStatusError) as ctx:
                image_generation._fetch_url_as_data_uri("https://cdn/x.png")

        self.assertIn("file not exist", str(ctx.exception))
        self.assertEqual(client.stream.call_count, attempts)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            list(retry_delays),
        )

    def test_rejects_non_http_scheme(self):
        # Validation happens before any client use, so no client is needed.
        with self.assertRaises(ValueError):
            image_generation._fetch_url_as_data_uri("ftp://cdn/x.png")
        with self.assertRaises(ValueError):
            image_generation._fetch_url_as_data_uri("file:///etc/passwd")

    def test_rejects_private_and_loopback_ip_hosts(self):
        for url in (
            "http://127.0.0.1/x.png",
            "http://169.254.169.254/latest/meta-data",  # cloud metadata
            "http://10.0.0.5/x.png",
            "http://[::1]/x.png",
        ):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    image_generation._fetch_url_as_data_uri(url)

    def test_rejects_body_exceeding_size_cap(self):
        client = _mock_stream_client(
            {"content-type": "image/png"}, [b"x" * 4, b"x" * 4]
        )
        with (
            patch.object(image_generation, "_image_fetch_client", client),
            patch.object(image_generation, "_MAX_IMAGE_BYTES", 5),
        ):
            with self.assertRaises(ValueError):
                image_generation._fetch_url_as_data_uri("https://cdn/big.png")

    def test_rejects_declared_content_length_over_cap(self):
        client = _mock_stream_client(
            {"content-type": "image/png", "content-length": "999"}, [b"x"]
        )
        with (
            patch.object(image_generation, "_image_fetch_client", client),
            patch.object(image_generation, "_MAX_IMAGE_BYTES", 5),
        ):
            with self.assertRaises(ValueError):
                image_generation._fetch_url_as_data_uri("https://cdn/big.png")


def _error_stream_ctx(status: int, body: bytes) -> MagicMock:
    """A .stream(...) context manager yielding a real httpx error response."""
    import httpx

    resp = httpx.Response(
        status, content=body, request=httpx.Request("GET", "https://cdn/x.png")
    )
    ctx = MagicMock()
    ctx.__enter__.return_value = resp
    ctx.__exit__.return_value = False
    return ctx


def _ok_stream_ctx(chunks: list[bytes]) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.headers = {"content-type": "image/png"}
    resp.iter_bytes.return_value = chunks
    ctx = MagicMock()
    ctx.__enter__.return_value = resp
    ctx.__exit__.return_value = False
    return ctx


class TestFetchUrlRetry(unittest.TestCase):
    """The hosted-URL fetch retries CDN-visibility 404s and transient errors.

    Z.ai's generations response can point at a file mfile.z.ai hasn't made
    visible yet, so the immediate fetch 404s with "file not exist" even though
    the image exists moments later. A 404 on a provider-returned URL is
    therefore retried, not trusted.
    """

    def test_404_then_success_is_retried(self):
        client = MagicMock()
        client.stream.side_effect = [
            _error_stream_ctx(404, b'{"RetCode":-148654, "ErrMsg":"file not exist"}'),
            _ok_stream_ctx([b"hello"]),
        ]
        with (
            patch.object(image_generation, "_image_fetch_client", client),
            patch.object(image_generation.time, "sleep") as sleep,
        ):
            uri = image_generation._fetch_url_as_data_uri("https://cdn/x.png")

        self.assertEqual(uri, "data:image/png;base64,aGVsbG8=")
        self.assertEqual(client.stream.call_count, 2)
        sleep.assert_called_once_with(image_generation._FETCH_RETRY_DELAYS_SECONDS[0])

    def test_transport_error_then_success_is_retried(self):
        import httpx

        client = MagicMock()
        client.stream.side_effect = [
            httpx.ConnectError("connection reset"),
            _ok_stream_ctx([b"hello"]),
        ]
        with (
            patch.object(image_generation, "_image_fetch_client", client),
            patch.object(image_generation.time, "sleep"),
        ):
            uri = image_generation._fetch_url_as_data_uri("https://cdn/x.png")

        self.assertEqual(uri, "data:image/png;base64,aGVsbG8=")
        self.assertEqual(client.stream.call_count, 2)

    def test_non_retryable_status_fails_immediately(self):
        import httpx

        client = MagicMock()
        client.stream.return_value = _error_stream_ctx(403, b"Access denied")
        with (
            patch.object(image_generation, "_image_fetch_client", client),
            patch.object(image_generation.time, "sleep") as sleep,
        ):
            with self.assertRaises(httpx.HTTPStatusError):
                image_generation._fetch_url_as_data_uri("https://cdn/x.png")

        self.assertEqual(client.stream.call_count, 1)
        sleep.assert_not_called()

    def test_persistent_404_exhausts_retries_and_raises(self):
        import httpx

        attempts = 1 + len(image_generation._FETCH_RETRY_DELAYS_SECONDS)
        client = MagicMock()
        client.stream.side_effect = [
            _error_stream_ctx(404, b'{"ErrMsg":"file not exist"}')
            for _ in range(attempts)
        ]
        with (
            patch.object(image_generation, "_image_fetch_client", client),
            patch.object(image_generation.time, "sleep") as sleep,
        ):
            with self.assertRaises(httpx.HTTPStatusError) as ctx:
                image_generation._fetch_url_as_data_uri("https://cdn/x.png")

        self.assertIn("file not exist", str(ctx.exception))
        self.assertEqual(client.stream.call_count, attempts)
        self.assertEqual(
            [c.args[0] for c in sleep.call_args_list],
            list(image_generation._FETCH_RETRY_DELAYS_SECONDS),
        )

    def test_size_cap_violation_is_not_retried(self):
        # An oversized body is a hard failure, not a transient one.
        client = MagicMock()
        client.stream.return_value = _ok_stream_ctx([b"x" * 4, b"x" * 4])
        with (
            patch.object(image_generation, "_image_fetch_client", client),
            patch.object(image_generation, "_MAX_IMAGE_BYTES", 5),
            patch.object(image_generation.time, "sleep") as sleep,
        ):
            with self.assertRaises(ValueError):
                image_generation._fetch_url_as_data_uri("https://cdn/big.png")

        self.assertEqual(client.stream.call_count, 1)
        sleep.assert_not_called()


class TestExtractImageInputs(unittest.TestCase):
    """Prompt + reference-image extraction from the user turns."""

    @staticmethod
    def _human(content):
        return {"role": "user", "content": content}

    def test_joins_text_across_turns_no_references(self):
        msgs = [self._human("a red cube"), self._human("make it blue")]
        prompt, refs = image_generation._extract_image_inputs(msgs)
        self.assertEqual(prompt, "a red cube\nmake it blue")
        self.assertEqual(refs, [])

    def test_mixed_text_and_image_does_not_splice_base64_into_prompt(self):
        # An image-to-image edit turn: text + an attached reference image. The
        # base64 blob must never leak into the prompt text.
        data_uri = "data:image/png;base64,QUJD"
        msgs = [
            self._human(
                [
                    {"type": "text", "text": "add a hat"},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ]
            )
        ]
        prompt, refs = image_generation._extract_image_inputs(msgs)
        self.assertEqual(prompt, "add a hat")
        self.assertEqual(refs, [data_uri])

    def test_extracts_image_block_with_base64_and_url(self):
        msgs = [
            self._human(
                [
                    {"type": "image", "base64": "QUJD", "mime_type": "image/webp"},
                    {"type": "image", "url": "https://cdn/ref.jpg"},
                ]
            )
        ]
        _, refs = image_generation._extract_image_inputs(msgs)
        self.assertEqual(refs, ["data:image/webp;base64,QUJD", "https://cdn/ref.jpg"])

    def test_only_latest_turn_references_are_returned(self):
        # An earlier edit turn carried an image; the latest turn carries a new
        # one. Only the latest turn's reference should be forwarded.
        msgs = [
            self._human(
                [
                    {"type": "text", "text": "first"},
                    {"type": "image_url", "image_url": {"url": "https://cdn/old.jpg"}},
                ]
            ),
            self._human(
                [
                    {"type": "text", "text": "second"},
                    {"type": "image_url", "image_url": {"url": "https://cdn/new.jpg"}},
                ]
            ),
        ]
        prompt, refs = image_generation._extract_image_inputs(msgs)
        self.assertEqual(prompt, "first\nsecond")
        self.assertEqual(refs, ["https://cdn/new.jpg"])

    def test_text_only_latest_turn_clears_stale_references(self):
        # Edit turn with an image, then a plain text follow-up: the text-only
        # latest turn means a fresh generation, so no stale reference rides along.
        msgs = [
            self._human(
                [
                    {"type": "text", "text": "first"},
                    {"type": "image_url", "image_url": {"url": "https://cdn/old.jpg"}},
                ]
            ),
            self._human("just text now"),
        ]
        _, refs = image_generation._extract_image_inputs(msgs)
        self.assertEqual(refs, [])

    def test_malformed_image_parts_are_ignored(self):
        msgs = [
            self._human(
                [
                    {"type": "text", "text": "p"},
                    {"type": "image_url", "image_url": {"url": None}},
                    {"type": "image_url", "image_url": 123},
                    {"type": "image", "base64": None},
                ]
            )
        ]
        prompt, refs = image_generation._extract_image_inputs(msgs)
        self.assertEqual(prompt, "p")
        self.assertEqual(refs, [])


class TestAspectRatioSupport(unittest.TestCase):
    """The public ratio -> provider-request translation, and the size tables.

    The tables are checked against each provider's documented size rules so a
    new entry that a provider would reject fails here rather than in
    production, where it would 400 the whole generation.
    """

    def test_auto_and_unset_take_the_provider_default(self):
        cfg = get_model_config(GPT_IMAGE)
        for value in (None, "auto", "", "  "):
            with self.subTest(value=value):
                self.assertEqual(image_generation.aspect_ratio_params(cfg, value), {})

    def test_ratio_is_trimmed_before_lookup(self):
        cfg = get_model_config(GPT_IMAGE)
        self.assertEqual(
            image_generation.aspect_ratio_params(cfg, " 16:9 "), {"size": "1536x864"}
        )

    def test_validate_rejects_unsupported_ratio_for_an_image_model(self):
        with self.assertRaisesRegex(ValueError, "Unsupported aspect_ratio"):
            image_generation.validate_aspect_ratio(GPT_IMAGE, "7:3")

    def test_validate_ignores_the_field_for_models_that_cannot_use_it(self):
        # Text models have no output shape to set; the field is a no-op there
        # rather than a rejection (old clients may send it unconditionally).
        image_generation.validate_aspect_ratio("gpt-4.1", "16:9")
        # An unknown model is reported by the normal request path, not here.
        image_generation.validate_aspect_ratio("not-a-model", "16:9")

    def test_gpt_image_sizes_satisfy_openai_size_constraints(self):
        # https://developers.openai.com/api/docs/guides/image-generation:
        # edges must be multiples of 16, the long:short ratio at most 3:1,
        # neither edge over 3840px, and total pixels within [655360, 8294400].
        sizes = get_model_config(GPT_IMAGE).image_aspect_ratios or {}
        self.assertIn("16:9", sizes)
        for ratio, size in sizes.items():
            with self.subTest(ratio=ratio):
                width, height = (int(part) for part in size.split("x"))
                self.assertEqual((width % 16, height % 16), (0, 0))
                self.assertLessEqual(max(width, height), 3840)
                self.assertLessEqual(max(width, height) / min(width, height), 3.0)
                self.assertGreaterEqual(width * height, 655_360)
                self.assertLessEqual(width * height, 8_294_400)
                # Pixel count stays in the band the flat per-image price
                # assumes (gpt-image-2 bills by output tokens, which scale
                # with area), and the size really is the advertised shape.
                self.assertLessEqual(width * height, 1_600_000)
                self._assert_matches_ratio(ratio, width, height)

    # ModelArk's documented explicit-size windows (docs.byteplus.com/en/docs/
    # ModelArk/1541523): Seedream 4.5 / 5.0 Lite accept nothing under
    # 2560x1440; Seedream 5.0 pro accepts [1280x720, 2048x2048x1.1025] and
    # prices by pixel count with the line at 2.61 MP.
    MODELARK_2K_FLOOR = 3_686_400
    SEEDREAM_5_PRO_FLOOR = 921_600
    SEEDREAM_5_PRO_CEILING = 4_624_220
    SEEDREAM_5_PRO_PRICE_LINE = 2_610_000

    def test_bytedance_2k_sizes_satisfy_modelark_size_constraints(self):
        # Seedream 4.0, 4.5, 5.0 Lite and Seedream 5.0's upper tier share the
        # 2K table, so it has to satisfy the tightest window across them —
        # and every entry must sit above the 5.0 price line, or the "2K" tier
        # would be billed $0.09 for an image ModelArk charges $0.045 for.
        sizes = get_model_config(SEEDREAM).image_aspect_ratios or {}
        high = get_model_config(SEEDANCE_5).image_resolutions["2K"]
        self.assertEqual(sizes, high.aspect_ratios)
        for model in (SEEDANCE, SEEDREAM_5_LITE):
            self.assertEqual(sizes, get_model_config(model).image_aspect_ratios)
        for ratio, size in sizes.items():
            with self.subTest(ratio=ratio):
                width, height = (int(part) for part in size.split("x"))
                self.assertGreaterEqual(width * height, self.MODELARK_2K_FLOOR)
                self.assertGreater(width * height, self.SEEDREAM_5_PRO_PRICE_LINE)
                self.assertLessEqual(width * height, self.SEEDREAM_5_PRO_CEILING)
                self.assertLessEqual(max(width, height) / min(width, height), 16)
                self._assert_matches_ratio(ratio, width, height)

    def test_seedance_5_default_tier_sizes_stay_under_the_price_line(self):
        # The 1.5K table is the point of the cheaper tier: every shape must be
        # a valid explicit size for Seedream 5.0 pro AND under 2.61 MP, else a
        # ratio pick would silently double the provider bill while the gateway
        # still charged the lower tier price.
        cfg = get_model_config(SEEDANCE_5)
        standard = cfg.image_resolutions["1.5K"]
        self.assertEqual(standard.aspect_ratios, cfg.image_aspect_ratios)
        self.assertEqual(
            set(standard.aspect_ratios), set(cfg.image_resolutions["2K"].aspect_ratios)
        )
        for ratio, size in standard.aspect_ratios.items():
            with self.subTest(ratio=ratio):
                width, height = (int(part) for part in size.split("x"))
                self.assertGreaterEqual(width * height, self.SEEDREAM_5_PRO_FLOOR)
                self.assertLessEqual(width * height, self.SEEDREAM_5_PRO_PRICE_LINE)
                self.assertLessEqual(max(width, height) / min(width, height), 16)
                self._assert_matches_ratio(ratio, width, height)

    def test_validate_resolution_mirrors_the_ratio_contract(self):
        image_generation.validate_resolution(SEEDANCE_5, None)
        image_generation.validate_resolution(SEEDANCE_5, "2K")
        with self.assertRaisesRegex(ValueError, "Unsupported resolution"):
            image_generation.validate_resolution(SEEDANCE_5, "4K")
        with self.assertRaisesRegex(ValueError, "single output resolution"):
            image_generation.validate_resolution(GPT_IMAGE, "2K")
        # Text models and unknown models ignore the field, as with the ratio.
        image_generation.validate_resolution("gpt-4.1", "2K")
        image_generation.validate_resolution("not-a-model", "2K")
        # The ratio validates against the selected tier's table.
        image_generation.validate_aspect_ratio(SEEDANCE_5, "21:9", "2K")
        with self.assertRaisesRegex(ValueError, "Unsupported aspect_ratio"):
            image_generation.validate_aspect_ratio(SEEDANCE_5, "7:3", "2K")

    def test_glm_sizes_are_zai_recommended_resolutions(self):
        # Z.ai documents these seven resolutions for glm-image and requires
        # both edges to be multiples of 32, within 512-2048px.
        sizes = get_model_config(GLM_IMAGE).image_aspect_ratios or {}
        self.assertEqual(
            set(sizes.values()),
            {
                "1280x1280",
                "1568x1056",
                "1056x1568",
                "1472x1088",
                "1088x1472",
                "1728x960",
                "960x1728",
            },
        )
        for ratio, size in sizes.items():
            with self.subTest(ratio=ratio):
                width, height = (int(part) for part in size.split("x"))
                self.assertEqual((width % 32, height % 32), (0, 0))
                self.assertGreaterEqual(min(width, height), 512)
                self.assertLessEqual(max(width, height), 2048)
                # Z.ai's own recommendations only approximate their labels.
                self._assert_matches_ratio(ratio, width, height, tolerance=0.03)

    def _assert_matches_ratio(self, ratio, width, height, tolerance=0.001):
        """Assert WxH is the shape its public ``aspect_ratio`` label claims."""
        left, right = (float(part) for part in ratio.split(":"))
        self.assertAlmostEqual(
            width / height, left / right, delta=(left / right) * tolerance
        )


class TestPerImageBilling(unittest.TestCase):
    """Flat per-image pricing, independent of token usage."""

    def setUp(self):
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

    @staticmethod
    def _zero_usage() -> dict:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def test_single_image_charged_flat_price(self):
        for model in (
            GROK_IMAGE,
            SEEDREAM,
            SEEDANCE,
            SEEDANCE_5,
            GLM_IMAGE,
            GPT_IMAGE,
            QWEN_IMAGE,
            KREA_3,
            MINIMAX_H3,
        ):
            with self.subTest(model=model):
                cfg = get_model_config(model)
                cost = compute_session_cost(model, self._zero_usage(), image_count=1)
                self.assertIsNotNone(cost)
                self.assertAlmostEqual(cost.cost_usd, cfg.per_image_price_usd, places=9)

    def test_resolution_tier_sets_the_per_image_price(self):
        usage = self._zero_usage()
        default = compute_session_cost(SEEDANCE_5, usage, image_count=1)
        standard = compute_session_cost(
            SEEDANCE_5, usage, image_count=1, resolution="1.5K"
        )
        high = compute_session_cost(SEEDANCE_5, usage, image_count=1, resolution="2K")
        self.assertEqual(default.cost_usd, Decimal("0.045"))
        self.assertEqual(standard.cost_usd, Decimal("0.045"))
        self.assertEqual(high.cost_usd, Decimal("0.09"))

    def test_default_tier_mirrors_the_flat_price_on_every_tiered_model(self):
        # Everything that knows nothing about tiers (the integration test,
        # chat-api's catalog quote, the "from" price) reads per_image_price_usd
        # and image_aspect_ratios, so they must be the default tier's.
        from tee_gateway.model_registry import SupportedModel

        tiered = [m.value for m in SupportedModel if m.value.image_resolutions]
        self.assertTrue(tiered, "expected at least one model with resolution tiers")
        for cfg in tiered:
            with self.subTest(model=cfg.api_name):
                self.assertIn(cfg.image_default_resolution, cfg.image_resolutions)
                default = cfg.image_resolutions[cfg.image_default_resolution]
                self.assertEqual(default.per_image_price_usd, cfg.per_image_price_usd)
                self.assertEqual(default.aspect_ratios, cfg.image_aspect_ratios)
                if default.per_reference_image_price_usd is not None:
                    self.assertEqual(
                        default.per_reference_image_price_usd,
                        cfg.per_reference_image_price_usd,
                    )

    def test_qwen_image_tiers_and_reference_images_are_billed(self):
        # WaveSpeed bills $0.04 / $0.075 per 1k / 2k output image, plus
        # $0.003 per input image on an edit.
        usage = self._zero_usage()
        cases = [
            ({}, Decimal("0.04")),
            ({"resolution": "2K"}, Decimal("0.075")),
            ({"reference_count": 3}, Decimal("0.049")),
            ({"resolution": "2K", "reference_count": 1}, Decimal("0.078")),
        ]
        for kwargs, expected in cases:
            with self.subTest(**kwargs):
                cost = compute_session_cost(QWEN_IMAGE, usage, image_count=1, **kwargs)
                self.assertEqual(cost.cost_usd, expected)

    def test_qwen_image_3_5_tiers_and_reference_images_are_billed(self):
        # WaveSpeed's own totals: $0.02 / $0.032 for a 1k / 2k edit of one
        # image, $0.092 / $0.104 with ten.
        usage = self._zero_usage()
        cases = [
            ({}, Decimal("0.012")),
            ({"resolution": "2K"}, Decimal("0.024")),
            ({"reference_count": 1}, Decimal("0.02")),
            ({"resolution": "2K", "reference_count": 1}, Decimal("0.032")),
            ({"reference_count": 10}, Decimal("0.092")),
            ({"resolution": "2K", "reference_count": 10}, Decimal("0.104")),
        ]
        for kwargs, expected in cases:
            with self.subTest(**kwargs):
                cost = compute_session_cost(
                    QWEN_IMAGE_3_5, usage, image_count=1, **kwargs
                )
                self.assertEqual(cost.cost_usd, expected)

    def test_seedream_5_5_tiers_and_reference_images_are_billed(self):
        # ModelArk: $0.020 at <= 1.5K, $0.035 at 2K, plus $0.008 per input image.
        usage = self._zero_usage()
        cases = [
            ({}, Decimal("0.02")),
            ({"resolution": "2K"}, Decimal("0.035")),
            ({"reference_count": 2}, Decimal("0.036")),
            ({"resolution": "2K", "reference_count": 1}, Decimal("0.043")),
        ]
        for kwargs, expected in cases:
            with self.subTest(**kwargs):
                cost = compute_session_cost(
                    SEEDREAM_5_5, usage, image_count=1, **kwargs
                )
                self.assertEqual(cost.cost_usd, expected)

    def test_krea_3_references_are_billed_at_the_tier_output_price(self):
        # WaveSpeed: $0.03 x output MP x (1 + references); 1K = 1 MP, 2K = 4 MP.
        usage = self._zero_usage()
        cases = [
            ({}, Decimal("0.03")),
            ({"reference_count": 1}, Decimal("0.06")),
            ({"reference_count": 8}, Decimal("0.27")),
            ({"resolution": "2K"}, Decimal("0.12")),
            ({"resolution": "2K", "reference_count": 1}, Decimal("0.24")),
        ]
        for kwargs, expected in cases:
            with self.subTest(**kwargs):
                cost = compute_session_cost(KREA_3, usage, image_count=1, **kwargs)
                self.assertEqual(cost.cost_usd, expected)

    def test_minimax_h3_reference_images_are_billed(self):
        # WaveSpeed: $0.03 at 1k/2k, $0.09 at 4k, plus $0.008 per input image.
        usage = self._zero_usage()
        cases = [
            ({}, Decimal("0.03")),
            ({"resolution": "1K"}, Decimal("0.03")),
            ({"resolution": "4K"}, Decimal("0.09")),
            ({"reference_count": 1}, Decimal("0.038")),
            ({"reference_count": 10}, Decimal("0.11")),
            ({"resolution": "4K", "reference_count": 2}, Decimal("0.106")),
        ]
        for kwargs, expected in cases:
            with self.subTest(**kwargs):
                cost = compute_session_cost(MINIMAX_H3, usage, image_count=1, **kwargs)
                self.assertEqual(cost.cost_usd, expected)

    def test_reference_images_free_on_models_without_a_reference_price(self):
        usage = self._zero_usage()
        cost = compute_session_cost(SEEDREAM, usage, image_count=1, reference_count=3)
        self.assertEqual(cost.cost_usd, get_model_config(SEEDREAM).per_image_price_usd)

    def test_reference_images_not_billed_when_no_image_was_produced(self):
        cost = compute_session_cost(
            QWEN_IMAGE, self._zero_usage(), image_count=0, reference_count=3
        )
        self.assertEqual(cost.cost_opg, 0)

    def test_cost_scales_with_image_count(self):
        cfg = get_model_config(GROK_IMAGE)
        one = compute_session_cost(GROK_IMAGE, self._zero_usage(), image_count=1)
        three = compute_session_cost(GROK_IMAGE, self._zero_usage(), image_count=3)
        self.assertIsNotNone(one)
        self.assertIsNotNone(three)
        self.assertAlmostEqual(three.cost_usd, cfg.per_image_price_usd * 3, places=9)
        self.assertGreater(three.cost_opg, one.cost_opg)

    def test_zero_images_is_free(self):
        cost = compute_session_cost(GROK_IMAGE, self._zero_usage(), image_count=0)
        self.assertIsNotNone(cost)
        self.assertEqual(cost.cost_opg, 0)


if __name__ == "__main__":
    unittest.main()
