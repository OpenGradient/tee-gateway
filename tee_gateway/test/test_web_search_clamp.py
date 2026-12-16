"""
Regression tests for ``web_search._clamp_int`` and ``execute_web_search_call``
argument coercion.

JSON allows ``Infinity``/``-Infinity``/``NaN`` in Python's parser and ``1e999``
decodes to ``inf``; ``int(float("inf"))`` raises ``OverflowError``, which must
not escape ``execute_web_search_call`` ("never raises").

Pure stdlib: ``httpx`` is stubbed only when it is not installed, since
``web_search`` imports it at module level.
"""

import json
import sys
import types
import unittest
from unittest.mock import patch

try:
    import httpx  # noqa: F401
except ImportError:  # pragma: no cover - only on minimal environments
    _stub = types.ModuleType("httpx")
    _stub.Timeout = lambda *a, **k: None
    _stub.Limits = lambda *a, **k: None
    _stub.Client = object
    _stub.Response = object
    _stub.HTTPError = Exception
    sys.modules["httpx"] = _stub

from tee_gateway import web_search as ws


class ClampIntTests(unittest.TestCase):
    def test_non_finite_floats_fall_back_to_default(self):
        for value in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(value=value):
                self.assertEqual(ws._clamp_int(value, 6, 1, 10), 6)

    def test_normal_values_are_clamped_and_coerced(self):
        self.assertEqual(ws._clamp_int(0, 6, 1, 10), 1)
        self.assertEqual(ws._clamp_int(5, 6, 1, 10), 5)
        self.assertEqual(ws._clamp_int(99, 6, 1, 10), 10)
        self.assertEqual(ws._clamp_int("4", 6, 1, 10), 4)
        self.assertEqual(ws._clamp_int(None, 6, 1, 10), 6)
        self.assertEqual(ws._clamp_int("bad", 6, 1, 10), 6)
        self.assertEqual(ws._clamp_int(True, 6, 1, 10), 6)


class ExecuteWebSearchCallTests(unittest.TestCase):
    def test_infinite_numeric_args_use_defaults(self):
        args = json.loads('{"query": "x", "num_results": Infinity, "recency_days": 1e999}')
        with patch.object(ws, "run_web_search") as run:
            ws.execute_web_search_call(args)
        run.assert_called_once_with("x", ws.DEFAULT_NUM_RESULTS, None)


if __name__ == "__main__":
    unittest.main()
