"""The generation parameters saved with each picture (the PNG "parameters" text Forge reads back in PNG Info)."""

from __future__ import annotations

import json

PROVIDER_KEY = "Cloud provider"
MODEL_KEY = "Cloud model"
OPTIONS_KEY = "Cloud options"
REQUEST_KEY = "Cloud request"
OUTPUT_KEY = "Cloud output"
_SKIP_IN_REQUEST = ("prompt", "negative_prompt")


def quote(text: str) -> str:
    """Forge's infotext quoting (modules/infotext_utils.quote): JSON-quote values holding a comma, colon or newline."""
    text = str(text)
    if "," not in text and "\n" not in text and ":" not in text:
        return text
    return json.dumps(text, ensure_ascii=False)


def _compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def build(*, prompt: str, negative_prompt: str, width: int, height: int, seed, provider: str, endpoint: str,
          title: str, options: dict, request: dict, output: str = "image") -> str:
    """Infotext for one cloud picture.

    `options` are what the person chose beyond Forge's controls (model options and Advanced JSON): PNG Info puts them
    back in the Advanced JSON box. `request` is the whole call without the prompts and pictures, for the record.
    """
    params = {"Size": f"{width}x{height}"}
    if seed is not None:
        params["Seed"] = seed
    params["Model"] = title
    params[PROVIDER_KEY] = provider
    params[MODEL_KEY] = endpoint
    if output == "video":
        params[OUTPUT_KEY] = "video"
    if options:
        params[OPTIONS_KEY] = _compact(options)
    shown = {k: v for k, v in request.items() if k not in _SKIP_IN_REQUEST and not _is_picture(v)}
    if shown:
        params[REQUEST_KEY] = _compact(shown)
    line = ", ".join(f"{k}: {quote(v)}" for k, v in params.items())
    negative = f"\nNegative prompt: {negative_prompt}" if negative_prompt else ""
    return f"{prompt}{negative}\n{line}"


def _is_picture(value) -> bool:
    if isinstance(value, str):
        return value.startswith("data:image/")
    if isinstance(value, list):
        return any(isinstance(v, str) and v.startswith("data:image/") for v in value)
    return False
