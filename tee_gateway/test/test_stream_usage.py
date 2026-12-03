"""StreamUsage: summing increments, keeping running totals, and telling the
two apart for a provider nobody has classified."""

import unittest

from tee_gateway.stream_usage import StreamUsage


def _usage(input_tokens: int, output_tokens: int, reasoning: int = 0) -> dict:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "reasoning": reasoning,
    }


def _result(chunks: list[dict], *, cumulative: bool = False):
    usage = StreamUsage(provider="openrouter", model="hy3", cumulative=cumulative)
    for chunk in chunks:
        usage.add(chunk)
    return usage.result()


class TestStreamUsage(unittest.TestCase):
    def test_no_usage_reported(self):
        self.assertIsNone(_result([]))

    def test_single_final_usage_chunk(self):
        # OpenAI with stream_options.include_usage: one usage chunk at the end.
        self.assertEqual(_result([_usage(113, 42)]), _usage(113, 42))

    def test_increments_are_summed(self):
        # Anthropic-style: input once, output on a later chunk.
        self.assertEqual(
            _result([_usage(113, 0), _usage(0, 40), _usage(0, 2)]),
            _usage(113, 42),
        )

    def test_gemini_negative_input_correction_is_still_an_increment(self):
        # langchain-google-genai turns Gemini's running totals into deltas and
        # can end with a negative input correction; that is not a repeat.
        self.assertEqual(
            _result([_usage(120, 10), _usage(0, 10), _usage(-7, 22)]),
            _usage(113, 42),
        )

    def test_known_cumulative_provider_keeps_latest(self):
        self.assertEqual(
            _result([_usage(10, 5), _usage(10, 20)], cumulative=True),
            _usage(10, 20),
        )

    def test_unknown_running_totals_are_detected_and_logged(self):
        # The Refuseless shape: the same prompt count on every chunk, output
        # growing by one. Summed, 1,150 chunks of a 113-token prompt would
        # bill ~130k input tokens.
        chunks = [_usage(113, n) for n in range(1, 1151)]
        usage = StreamUsage(
            provider="refuseless", model="kimi-k3.1-pro-abliterated", cumulative=False
        )
        for chunk in chunks:
            usage.add(chunk)

        self.assertTrue(usage.looks_cumulative())
        with self.assertLogs("tee_gateway.stream_usage", level="ERROR") as logs:
            result = usage.result()
        self.assertEqual(result, _usage(113, 1150))
        self.assertIn("refuseless", logs.output[0])
        self.assertIn("kimi-k3.1-pro-abliterated", logs.output[0])

    def test_known_cumulative_provider_is_not_logged(self):
        usage = StreamUsage(provider="x-ai", model="grok-4.3", cumulative=True)
        usage.add(_usage(10, 5))
        usage.add(_usage(10, 20))
        with self.assertNoLogs("tee_gateway.stream_usage", level="ERROR"):
            self.assertEqual(usage.result(), _usage(10, 20))

    def test_different_positive_input_counts_are_not_a_repeat(self):
        # Two different positive counts don't look like a running total, so
        # the sum stands rather than billing only the last chunk.
        self.assertEqual(
            _result([_usage(100, 0), _usage(13, 42)]),
            _usage(113, 42),
        )


if __name__ == "__main__":
    unittest.main()
