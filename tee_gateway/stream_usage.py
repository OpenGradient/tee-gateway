"""Total up the usage a provider reports across one streamed reply.

Providers report streamed usage in one of two shapes, and LangChain passes
both through unchanged for OpenAI-compatible providers:

- **Increments**: each chunk carries what that chunk added (most providers
  send a single usage chunk at the end, which is the same thing). The reply's
  usage is the sum.
- **Running totals**: each chunk carries everything so far. The reply's usage
  is the latest chunk; summing counts the prompt once per chunk and the output
  roughly quadratically.

Known running-total providers are named by the caller (``cumulative``). Any
other provider is checked as it streams: the prompt does not grow while a
reply is generated, so an increment stream reports a positive input count on
one chunk at most (Gemini's adapter can add a negative correction on its last
chunk, which is not positive). The same positive input count on two or more
chunks is a running total, so the latest chunk is billed instead of the sum,
and the provider is logged so it can be added to the known list.

This catches running totals only when the input count repeats. A provider
that sent the prompt count once and running output totals on every chunk
would look like an increment stream; nothing seen so far does that.
"""

import logging
from collections import Counter
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class StreamUsage:
    """Usage reported across one streamed reply. Feed each chunk's normalized
    usage (``input_tokens``, ``output_tokens``, ``total_tokens``,
    ``reasoning``) to :meth:`add`, then read :meth:`result`."""

    def __init__(self, *, provider: str, model: str, cumulative: bool) -> None:
        self._provider = provider
        self._model = model
        self._cumulative = cumulative
        self._summed: Optional[Dict[str, int]] = None
        self._latest: Optional[Dict[str, int]] = None
        self._reports = 0
        self._input_counts: Counter[int] = Counter()

    def add(self, usage: Dict[str, int]) -> None:
        self._reports += 1
        self._latest = dict(usage)
        if self._summed is None:
            self._summed = {}
        for key, value in usage.items():
            self._summed[key] = self._summed.get(key, 0) + value
        input_tokens = usage.get("input_tokens", 0)
        if input_tokens > 0:
            self._input_counts[input_tokens] += 1

    def looks_cumulative(self) -> bool:
        """True when the same positive input count arrived on 2+ chunks."""
        return any(count >= 2 for count in self._input_counts.values())

    def result(self) -> Optional[Dict[str, int]]:
        """The reply's usage, or None when no chunk reported any."""
        if self._latest is None or self._summed is None:
            return None
        if self._cumulative:
            return self._latest
        if self.looks_cumulative():
            # Counts only: never log anything from the prompt or the reply.
            logger.error(
                "Provider %s (model %s) streamed running usage totals on %d "
                "usage chunks; billing the latest total (%d input / %d output "
                "tokens) instead of the sum (%d / %d). Add the provider to the "
                "cumulative-usage providers.",
                self._provider,
                self._model,
                self._reports,
                self._latest.get("input_tokens", 0),
                self._latest.get("output_tokens", 0),
                self._summed.get("input_tokens", 0),
                self._summed.get("output_tokens", 0),
            )
            return self._latest
        return self._summed
