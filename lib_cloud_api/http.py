"""Plain-HTTP helpers shared by the provider clients: error text, interruptible calls, data URIs, sizes."""

from __future__ import annotations

import base64
import os
import threading
import time
from typing import Callable

from .errors import CloudError, Interrupted

USER_AGENT = "sd-cloud-api/0.1"


def base_url(provider_id: str, default: str) -> str:
    """The provider's API root. SD_CLOUD_API_<ID>_URL points a client at another server with the same API (a local
    mock, for tests)."""
    return os.environ.get(f"SD_CLOUD_API_{provider_id.upper()}_URL", default).rstrip("/")


def session():
    import requests

    return requests.Session()


def json_body(response):
    try:
        return response.json()
    except ValueError:
        return None


def error_text(response, limit: int = 600) -> str:
    """The most readable message in an error answer: {"error": {"message"}}, {"message"}, {"detail"}..."""
    body = json_body(response)
    if body is None:
        return (getattr(response, "text", "") or "").strip()[:limit]
    return _find_message(body)[:limit]


def _find_message(body) -> str:
    if isinstance(body, str):
        return body.strip()
    if isinstance(body, list):
        return "; ".join(m for m in (_find_message(b) for b in body) if m)
    if not isinstance(body, dict):
        return str(body)
    for key in ("error", "detail", "message", "msg", "title"):
        value = body.get(key)
        if isinstance(value, (dict, list)):
            found = _find_message(value)
            if found:
                return found
        elif value:
            return str(value).strip()
    return ""


def blocking(fn: Callable[[], object], should_stop: Callable[[], bool] | None, *, what: str,
             poll: float = 0.25, sleep: Callable[[float], None] = time.sleep):
    """Run fn() (one long HTTP request) in a thread so Interrupt answers at once. The request itself cannot be
    taken back: the provider may still finish it and charge for it, which the message says."""
    if should_stop is None:
        return fn()
    box: dict = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as e:  # handed to the caller
            box["error"] = e

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    while worker.is_alive():
        if should_stop():
            raise Interrupted(f"Interrupted: stopped waiting for {what}. The request was already sent and may still "
                              "be charged.")
        worker.join(poll)
    if "error" in box:
        raise box["error"]
    return box.get("value")


def split_data_uri(uri: str) -> tuple[str, bytes]:
    """('image/png', b'...') from 'data:image/png;base64,...'."""
    head, _, data = uri.partition(",")
    mime = head[5:].split(";")[0] or "application/octet-stream"
    return mime, base64.b64decode(data)


def is_data_uri(value) -> bool:
    return isinstance(value, str) and value.startswith("data:")


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def decode_b64(text: str) -> bytes:
    if text.startswith("data:"):
        return split_data_uri(text)[1]
    return base64.b64decode(text)


def need_key(provider_label: str, setting: str, env: tuple) -> CloudError:
    names = " or ".join(env)
    return CloudError(f"No {provider_label} API key. Add it in Settings → Cloud API ({setting}), or set {names}.")


HINTS = {
    401: "{label} rejected the API key (401): {detail} Check the key in Settings → Cloud API.",
    402: "{label} says the account has no credit left (402): {detail}",
    403: "{label} refused the request (403): {detail}",
    404: "{label} could not find this model (404): {detail}",
    413: "The pictures are too large for one {label} request (413). Use smaller pictures.",
    422: "The model rejected the input (422): {detail}",
    429: "{label} is limiting requests from this key (429). Try again shortly. {detail}",
    "4xx": "{label} rejected the request ({code}): {detail}",
    "5xx": "{label} failed to {action} ({code}): {detail}",
}


def check(response, label: str, action: str, hints: dict | None = None):
    """The response itself when it succeeded, else a CloudError written for the person."""
    code = response.status_code
    if code < 400:
        return response
    table = {**HINTS, **(hints or {})}
    template = table.get(code) or table["5xx" if code >= 500 else "4xx"]
    detail = error_text(response) or "no details given"
    raise CloudError(template.format(label=label, detail=detail, action=action, code=code).strip())


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
