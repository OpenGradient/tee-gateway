"""The pre-launch model check, run against a faked provider."""

import importlib.util
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from tee_gateway.controllers import chat_controller
from tee_gateway.model_registry import SupportedModel, get_model_config
from tee_gateway.providers.types import ChatResult, StreamChunk

_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "check_new_model", _ROOT / "scripts" / "check_new_model.py"
)
assert _spec is not None and _spec.loader is not None
check = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = check
_spec.loader.exec_module(check)

MODEL = "kimi-k3.1-pro-abliterated"  # served by Refuseless
COUNT = " ".join(str(n) for n in range(1, 61))


def _usage(prompt: int, completion: int, **extra) -> dict:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        **extra,
    }


GOOD = _usage(2200, 120)


class TestCheckNewModel(unittest.TestCase):
    def setUp(self) -> None:
        env = patch.dict("os.environ", {"REFUSELESS_API_KEY": "k", "XAI_API_KEY": "k"})
        env.start()
        self.addCleanup(env.stop)
        # configure_gateway replaces these for the process; put them back.
        for module in (chat_controller, check.image_generation):
            keep = patch.object(module, "get_tee_keys", module.get_tee_keys)
            keep.start()
            self.addCleanup(keep.stop)
        check.configure_gateway()

    def _run(self, *, usage=GOOD, stream_usage=GOOD, model=MODEL, text=COUNT):
        def stream(messages, *, tools=None, **_):
            if tools:
                call = {"index": 0, "id": "c", "name": "get_weather", "arguments": "{}"}
                yield StreamChunk(tool_call_deltas=[call], usage=_usage(60, 12))
                return
            yield StreamChunk(text=text)
            yield StreamChunk(usage=stream_usage, finish_reason="stop")

        with (
            patch.object(
                chat_controller,
                "invoke_chat",
                return_value=ChatResult(content=text, usage=usage),
            ),
            patch.object(chat_controller, "stream_chat", side_effect=stream),
        ):
            return check.check_model(model)

    def test_a_working_model_passes(self) -> None:
        report = self._run()
        self.assertEqual(report.failures, [])
        self.assertEqual(report.warnings, [])
        self.assertEqual(report.passed, ["reply", "streamed reply", "tools"])
        self.assertGreater(report.spent_usd, 0)

    def test_usage_counted_once_per_chunk_fails(self) -> None:
        # The Refuseless incident: running totals summed over the stream. The
        # cost agrees with this usage, so only the text can give it away.
        for chunks in (3, 120):
            with self.subTest(chunks=chunks):
                report = self._run(stream_usage=_usage(2200 * chunks, 120))
                self.assertEqual(report.status, "FAILED")
                self.assertIn("input tokens", report.failures[0])
        report = self._run(stream_usage=_usage(2200, sum(range(121))))
        self.assertIn("output tokens", report.failures[0])

    def test_a_provider_cost_above_the_registry_price_fails(self) -> None:
        cfg = get_model_config("grok-4.3")
        listed = 2200 * cfg.input_price_usd + 120 * cfg.output_price_usd
        over = _usage(2200, 120, provider_cost_usd=listed * 2)
        self.assertEqual(self._run(usage=over, model="grok-4.3").status, "FAILED")
        under = _usage(2200, 120, provider_cost_usd=listed / 4)
        report = self._run(usage=under, model="grok-4.3")
        self.assertEqual(report.status, "passed")
        self.assertEqual(len(report.warnings), 1)

    def test_a_refused_request_fails_with_the_providers_reason(self) -> None:
        with (
            patch.object(
                chat_controller, "invoke_chat", side_effect=ValueError("no access")
            ),
            patch.object(
                chat_controller, "stream_chat", side_effect=ValueError("no access")
            ),
        ):
            report = check.check_model(MODEL)
        self.assertEqual(len(report.failures), 3)
        self.assertEqual(report.passed, [])

    def test_a_missing_key_is_not_a_pass(self) -> None:
        with patch.dict("os.environ", {"REFUSELESS_API_KEY": ""}):
            report = check.check_model(MODEL)
        self.assertEqual(report.status, "NOT CHECKED")
        self.assertIn("REFUSELESS_API_KEY", check.render([report]))

    def test_image_models_are_checked_for_bytes_and_flat_price(self) -> None:
        name = "grok-imagine-image-2.0"
        good = [check._red_square()], 1
        with patch.object(check.image_generation, "generate_images") as generate:
            generate.return_value = good
            report = check.check_model(name)
            self.assertEqual(report.failures, [])
            self.assertGreater(report.spent_usd, Decimal(0))
            generate.return_value = ["data:image/png;base64,AAAA"], 1
            self.assertEqual(check.check_model(name).status, "FAILED")

    def test_changed_models_finds_new_and_edited_entries(self) -> None:
        path = _ROOT / "tee_gateway" / "model_registry.py"
        self.assertEqual(check.changed_models(check.load_registry(path)), [])

        class Old:
            SupportedModel = [
                m
                for m in check.load_registry(path).SupportedModel
                if m.name != SupportedModel.SEEDREAM_5_5.name
            ]

        self.assertEqual(check.changed_models(Old), ["seedream-5.5"])

    def test_every_registered_provider_has_a_key_name(self) -> None:
        self.assertEqual(
            {m.value.provider for m in SupportedModel} - set(check.KEY_NAMES), set()
        )


if __name__ == "__main__":
    unittest.main()
