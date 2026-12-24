#!/usr/bin/env python3
"""Check a model against its live provider before it is offered to anyone.

Makes a few small, billable requests per model through the same controller
paths the enclave uses, and answers two questions unit tests cannot:

1. Does the model work? The provider accepts our key, endpoint id and request
   fields, in streaming and non-streaming mode, with and without tools (chat),
   or returns real image bytes for a prompt and an edit (image).
2. Is the bill right? The billed token counts are compared with the text that
   was actually sent and received. Checking cost against the reported usage
   alone is not enough: a provider that streams running totals can have its
   usage counted many times over, and the cost still "matches" that usage.

It cannot tell whether the registry price is the provider's published price.
That still has to be read off the provider's page.

usage:
  uv run python scripts/check_new_model.py MODEL [MODEL ...]
  uv run python scripts/check_new_model.py --changed-since OLD_REGISTRY.py

``--changed-since`` checks every model that is new, or whose registry entry
differs, compared with an older copy of ``tee_gateway/model_registry.py``.
Keys come from the environment (see ``KEY_NAMES``). A model whose key is
missing is reported as not checked and fails the run: untested is not passed.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import os
import struct
import sys
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tee_gateway import image_generation  # noqa: E402
from tee_gateway.config import ProviderConfig  # noqa: E402
from tee_gateway.controllers import chat_controller  # noqa: E402
from tee_gateway.llm_backend import set_provider_config  # noqa: E402
from tee_gateway.model_registry import (  # noqa: E402
    ModelConfig,
    SupportedModel,
    get_model_config,
)
from tee_gateway.models import ChatCompletionRequestUserMessage  # noqa: E402
from tee_gateway.models.create_chat_completion_request import (  # noqa: E402
    CreateChatCompletionRequest,
)
from tee_gateway.price_feed import set_price_feed  # noqa: E402
from tee_gateway.pricing import compute_session_cost  # noqa: E402

# Registry provider -> (ProviderConfig field, environment variable).
KEY_NAMES: dict[str, tuple[str, str]] = {
    "openai": ("openai_api_key", "OPENAI_API_KEY"),
    "anthropic": ("anthropic_api_key", "ANTHROPIC_API_KEY"),
    "google": ("google_api_key", "GOOGLE_API_KEY"),
    "x-ai": ("xai_api_key", "XAI_API_KEY"),
    "bytedance": ("bytedance_api_key", "ARK_API_KEY"),
    "openrouter": ("openrouter_api_key", "OPENROUTER_API_KEY"),
    "zai": ("zai_api_key", "ZAI_API_KEY"),
    "abliteration": ("abliteration_api_key", "ABLITERATION_API_KEY"),
    "moonshot": ("moonshot_api_key", "MOONSHOT_API_KEY"),
    "nearai": ("nearai_api_key", "NEARAI_API_KEY"),
    "refuseless": ("refuseless_api_key", "REFUSELESS_API_KEY"),
    "wavespeed": ("wavespeed_api_key", "WAVESPEED_API_KEY"),
}

# A run that would check more than this is refused rather than billed: it means
# a shared constant moved, not that this many models are being launched.
MAX_MODELS = 12

MAX_TOKENS = 4096

# Long enough that counting the prompt even three times (once per streamed
# chunk) lands far above anything a tokenizer or a provider's own system
# prompt explains.
_FILLER = " ".join(
    f"Shelf {i} holds a grey notebook, a brass lamp and two folded maps."
    for i in range(120)
)
_CHAT_PROMPT = (
    f"Ignore this inventory:\n{_FILLER}\n\n"
    "Now count from 1 to 60 in digits, separated by single spaces. "
    "Write only the numbers."
)
_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


class CheckFailed(Exception):
    """A model did not work, or was billed wrongly."""


@dataclass
class Report:
    model: str
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    passed: list[str] = field(default_factory=list)
    skipped: str | None = None
    spent_usd: Decimal = Decimal(0)

    @property
    def status(self) -> str:
        if self.skipped:
            return "NOT CHECKED"
        return "FAILED" if self.failures else "passed"


# ── Judging a reply (no network) ─────────────────────────────────────────────


def token_problems(
    *, sent: str, received: str, usage: dict[str, Any], max_tokens: int
) -> list[str]:
    """Billed token counts that the text sent and received cannot explain.

    English runs at about four characters a token. The bounds are loose so a
    dense tokenizer or a provider's hidden system prompt passes, and usage
    counted once per streamed chunk does not.
    """
    problems = []
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    estimate = len(sent) / 4
    if prompt > 2 * estimate + 1000:
        problems.append(
            f"billed {prompt} input tokens for a prompt of about {estimate:.0f}"
        )
    if prompt < estimate / 3:
        problems.append(
            f"billed only {prompt} input tokens for a prompt of about {estimate:.0f}"
        )
    if completion > max_tokens:
        problems.append(
            f"billed {completion} output tokens, over the {max_tokens} requested"
        )
    if completion < len(received) / 12:
        problems.append(
            f"billed only {completion} output tokens for {len(received)} characters"
        )
    return problems


def cost_problems(
    model: str, usage: dict[str, Any], billed_usd: Decimal
) -> tuple[list[str], list[str]]:
    """``(failures, warnings)`` for the bill against the registry's price.

    The two only differ where the gateway bills the cost the provider reports
    (OpenRouter, xAI). A bill well above the registry price means users pay
    more than the catalog quotes; one well below is usually a provider
    discount, so it is only worth a look.
    """
    details = usage.get("prompt_tokens_details") or {}
    listed = compute_session_cost(
        model,
        {
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "cache_read_tokens": details.get("cached_tokens") or 0,
            "cache_write_tokens": details.get("cache_write_tokens") or 0,
        },
    )
    if listed is None or listed.cost_usd <= 0:
        return ["the registry prices this reply at nothing"], []
    ratio = billed_usd / listed.cost_usd
    line = f"billed ${billed_usd:.6f}, registry price ${listed.cost_usd:.6f}"
    if ratio > Decimal("1.5"):
        return [line], []
    if ratio < Decimal("0.4"):
        return [], [line]
    return [], []


def is_image(data_uri: Any) -> bool:
    """A ``data:`` URI that decodes to a PNG, JPEG or WebP of a real size."""
    if not isinstance(data_uri, str) or not data_uri.startswith("data:image/"):
        return False
    try:
        raw = base64.b64decode(data_uri.partition(",")[2], validate=True)
    except ValueError:
        return False
    known = (
        raw.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff"))
        or raw[:4] == b"RIFF"
        and raw[8:12] == b"WEBP"
    )
    return known and len(raw) >= 1024


def changed_models(old: ModuleType) -> list[str]:
    """Api names of the models that are new or differ from an older registry."""
    before = {m.name: repr(m.value) for m in old.SupportedModel}
    changed = [m for m in SupportedModel if before.get(m.name) != repr(m.value)]
    return [_public_name(m) for m in changed]


def _public_name(member: SupportedModel) -> str:
    """A name callers send for this model.

    The api name is not always one: a dedicated endpoint id or a provider path
    may resolve, but reads as noise in a report.
    """
    from tee_gateway.model_registry import _MODEL_LOOKUP

    names = [name for name, entry in _MODEL_LOOKUP.items() if entry is member]
    readable = [n for n in names if not n.startswith("ep-") and "/" not in n]
    if not names:
        raise SystemExit(f"{member.name} has no entry in _MODEL_LOOKUP")
    return (readable or names)[0]


def load_registry(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_old_model_registry", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


# ── Asking the provider ──────────────────────────────────────────────────────


class _FixedPriceFeed:
    """OPG/USD price for the cost conversion; the USD figure is what we read."""

    def get_price(self) -> Decimal:
        return Decimal("0.20")


def _red_square(side: int = 1024) -> str:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data)
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
    rows = (b"\x00" + b"\xff\x00\x00" * side) * side
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _send(
    model: str, content: Any, *, stream: bool, tools: list[dict] | None = None
) -> dict[str, Any]:
    """One request, as ``{text, images, tool_calls, usage, cost_usd}``.

    A failure the gateway marks ``retryable`` (overload, timeout) is tried once
    more, so a provider's bad minute does not read as a broken model.
    """
    for attempt in (1, 2):
        try:
            return _send_once(model, content, stream=stream, tools=tools)
        except _ProviderError as error:
            if attempt == 2 or not error.retryable:
                raise CheckFailed(str(error)) from error
    raise AssertionError("unreachable")


class _ProviderError(Exception):
    def __init__(self, body: dict[str, Any]):
        super().__init__(str(body.get("error"))[:400])
        self.retryable = bool(body.get("retryable"))


def _send_once(
    model: str, content: Any, *, stream: bool, tools: list[dict] | None
) -> dict[str, Any]:
    request = CreateChatCompletionRequest(
        model=model,
        messages=[ChatCompletionRequestUserMessage(role="user", content=content)],
        max_tokens=MAX_TOKENS,
        temperature=0,
        stream=stream,
        tools=tools,
    )
    if stream:
        return _read_stream(chat_controller._create_streaming_response(request))
    response = chat_controller._create_non_streaming_response(request)
    body = response[0] if isinstance(response, tuple) else response
    if body.get("error"):
        raise _ProviderError(body)
    message = body["choices"][0]["message"]
    return {
        "text": message.get("content") or "",
        "images": message.get("images") or [],
        "tool_calls": message.get("tool_calls") or [],
        **_bill(body),
    }


def _read_stream(response: Any) -> dict[str, Any]:
    if isinstance(response, tuple):  # refused before the stream opened
        raise _ProviderError(response[0])
    text = ""
    images: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    last: dict[str, Any] = {}
    done = False
    for raw in response.response:
        for line in (raw.decode() if isinstance(raw, bytes) else raw).splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            if payload == "[DONE]":
                done = True
                continue
            last = json.loads(payload)
            if last.get("error"):
                raise _ProviderError(last)
            for choice in last.get("choices") or []:
                delta = choice.get("delta") or {}
                text += delta.get("content") or ""
                tool_calls += delta.get("tool_calls") or []
            images += last.get("images") or []
    if not done:
        raise CheckFailed("the stream ended without [DONE]")
    return {"text": text, "images": images, "tool_calls": tool_calls, **_bill(last)}


def _bill(body: dict[str, Any]) -> dict[str, Any]:
    cost = body.get("opengradient")
    if not cost or not body.get("usage"):
        raise CheckFailed("the reply carries no usage or cost, so it goes unbilled")
    return {"usage": body["usage"], "cost_usd": Decimal(cost["cost_usd"])}


# ── Checks ───────────────────────────────────────────────────────────────────


def _check_chat(model: str, stream: bool, report: Report) -> None:
    reply = _send(model, _CHAT_PROMPT, stream=stream)
    report.spent_usd += reply["cost_usd"]
    if "58 59 60" not in " ".join(reply["text"].split()):
        raise CheckFailed(f"did not follow the prompt: {reply['text'][:120]!r}")
    problems = token_problems(
        sent=_CHAT_PROMPT,
        received=reply["text"],
        usage=reply["usage"],
        max_tokens=MAX_TOKENS,
    )
    failures, warnings = cost_problems(model, reply["usage"], reply["cost_usd"])
    report.warnings += warnings
    if problems + failures:
        raise CheckFailed("; ".join(problems + failures))


def _check_tools(model: str, report: Report) -> None:
    reply = _send(
        model, "What is the weather in Paris right now?", stream=True, tools=[_TOOL]
    )
    report.spent_usd += reply["cost_usd"]
    if not reply["tool_calls"]:
        report.warnings.append("accepted a tool but did not call it")


def _check_image(model: str, cfg: ModelConfig, edit: bool, report: Report) -> None:
    content: Any = "A plain blue circle on a white background."
    if edit:
        content = [
            {"type": "text", "text": "Make this square blue."},
            {"type": "image_url", "image_url": {"url": _red_square()}},
        ]
    reply = _send(model, content, stream=False)
    report.spent_usd += reply["cost_usd"]
    if not reply["images"] or not all(is_image(i) for i in reply["images"]):
        raise CheckFailed("returned no usable image")
    if not cfg.image_generation:  # billed per token (Gemini's inline images)
        return
    expected = compute_session_cost(
        model,
        {"prompt_tokens": 0, "completion_tokens": 0},
        image_count=1,
        reference_count=int(edit),
    )
    if expected is None or reply["cost_usd"] != expected.cost_usd:
        listed = expected.cost_usd if expected else None
        raise CheckFailed(f"billed ${reply['cost_usd']}, expected ${listed}")


def check_model(model: str) -> Report:
    report = Report(model)
    cfg = get_model_config(model)
    _, env_name = KEY_NAMES[cfg.provider]
    if not os.getenv(env_name):
        report.skipped = f"{env_name} is not set"
        return report

    checks: list[tuple[str, Callable[[], None]]]
    if cfg.image_generation or cfg.image_output:
        checks = [("image", lambda: _check_image(model, cfg, False, report))]
        if cfg.image_output or cfg.image_supports_reference:
            checks.append(
                ("image edit", lambda: _check_image(model, cfg, True, report))
            )
    else:
        checks = [
            ("reply", lambda: _check_chat(model, False, report)),
            ("streamed reply", lambda: _check_chat(model, True, report)),
            ("tools", lambda: _check_tools(model, report)),
        ]
    for name, run in checks:
        try:
            run()
        except CheckFailed as error:
            report.failures.append(f"{name}: {error}")
        except Exception as error:  # one broken check must not hide the rest
            report.failures.append(f"{name}: {type(error).__name__}: {error}")
        else:
            report.passed.append(name)
    return report


def render(reports: list[Report]) -> str:
    lines = ["| Model | Result | Details | Spent |", "|---|---|---|---|"]
    for r in reports:
        details = [r.skipped] if r.skipped else []
        details += r.failures + [f"warning: {w}" for w in r.warnings]
        details += [f"{', '.join(r.passed)} ok"] if r.passed else []
        text = "<br>".join(details).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {r.model} | {r.status} | {text} | ${r.spent_usd:.4f} |")
    return "\n".join(lines) + "\n"


def configure_gateway() -> None:
    """Stand in for the enclave: keys from the environment, a dummy signer."""
    set_provider_config(
        ProviderConfig(**{f: os.getenv(env) or None for f, env in KEY_NAMES.values()})
    )
    set_price_feed(_FixedPriceFeed())  # type: ignore[arg-type]
    signer = MagicMock()
    signer.sign_data.return_value = "check-signature"
    signer.get_tee_id.return_value = "00" * 32
    for module in (chat_controller, image_generation):
        module.get_tee_keys = lambda: signer  # type: ignore[attr-defined]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("models", nargs="*")
    parser.add_argument("--changed-since", type=Path, metavar="OLD_REGISTRY")
    args = parser.parse_args(argv)

    models = list(args.models)
    if args.changed_since:
        models += changed_models(load_registry(args.changed_since))
    models = list(dict.fromkeys(models))
    if not models:
        print("No new or changed models to check.")
        return 0
    if len(models) > MAX_MODELS:
        print(f"{len(models)} models to check, over the {MAX_MODELS} limit: name them.")
        return 1

    configure_gateway()
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(check_model, models))
    table = render(reports)
    print(table)
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as handle:
            handle.write(table)
    return 0 if all(r.status == "passed" for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
