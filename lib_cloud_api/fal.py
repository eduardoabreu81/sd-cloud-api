"""A small client for fal's queue API over plain HTTP.

Documented flow (https://fal.ai/docs/documentation/model-apis/inference/queue): POST the model's input to
https://queue.fal.run/{model_id}; the answer carries status_url, response_url and cancel_url, which are used as
given (they hold only owner/app, never the endpoint path). Status is IN_QUEUE, IN_PROGRESS or COMPLETED; a failed
request is COMPLETED too, with `error` and `error_type`. The result is the model's own output JSON.
"""

from __future__ import annotations

import base64
import os
import time
from typing import Callable

from .errors import CloudError, Interrupted
from .http import USER_AGENT, base_url

# SD_CLOUD_API_FAL_QUEUE_URL (or SD_CLOUD_API_FAL_URL) points the client at another queue with the same API
QUEUE_URL = os.environ.get("SD_CLOUD_API_FAL_QUEUE_URL") or base_url("fal", "https://queue.fal.run")


def _detail(response) -> str:
    try:
        body = response.json()
    except ValueError:
        return (response.text or "").strip()[:600]
    detail = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, list):
        parts = []
        for item in detail:
            if isinstance(item, dict):
                loc = ".".join(str(p) for p in item.get("loc", []) if p != "body")
                parts.append(f"{loc}: {item.get('msg', item.get('type', ''))}" if loc else str(item.get("msg", "")))
            else:
                parts.append(str(item))
        return "; ".join(p for p in parts if p)
    if isinstance(body, dict) and not detail:
        detail = body.get("error") or body.get("message")
    return str(detail or "").strip()[:600]


def _check(response, action: str):
    code = response.status_code
    if code < 400:
        return response
    detail = _detail(response)
    if code == 401:
        raise CloudError(f"fal rejected the API key (401): {detail or 'no details given'}. Check the key in Settings → Cloud API.")
    if code == 403:
        raise CloudError(f"fal refused the request (403): {detail or 'check your balance, spending limit or key permissions'}.")
    if code == 404:
        raise CloudError(f"fal could not find this model or request (404): {detail or action}.")
    if code == 413:
        raise CloudError("The pictures are too large for one request (fal accepts up to 64 MiB). Use smaller pictures.")
    if code == 422:
        raise CloudError(f"The model rejected the input (422): {detail}")
    if code == 429:
        raise CloudError(f"fal's queue for this model is full (429). Try again shortly. {detail}".strip())
    if code == 499:
        raise Interrupted("The request was cancelled.")
    raise CloudError(f"fal failed to {action} ({code}): {detail or 'server error'}. fal does not charge for these.")


class FalClient:
    def __init__(self, key: str, session=None, *, poll_interval: float = 1.0, timeout: float = 900.0,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        if not key or not key.strip():
            raise CloudError("No fal API key. Add it in Settings → Cloud API, or set the FAL_KEY environment variable.")
        if session is None:
            import requests

            session = requests.Session()
        self.session = session
        self.headers = {"Authorization": f"Key {key.strip()}", "User-Agent": USER_AGENT}
        self.poll_interval, self.timeout, self.sleep, self.clock = poll_interval, timeout, sleep, clock

    def submit(self, endpoint_id: str, arguments: dict) -> dict:
        r = self.session.post(f"{QUEUE_URL}/{endpoint_id}", json=arguments, headers=self.headers, timeout=120)
        info = _check(r, "accept the request").json()
        if not info.get("status_url") or not info.get("response_url"):
            raise CloudError("fal accepted the request but sent no status address.")
        return info

    def status(self, info: dict) -> dict:
        return _check(self.session.get(info["status_url"], headers=self.headers, timeout=60), "report the status").json()

    def result(self, info: dict) -> dict:
        return _check(self.session.get(info["response_url"], headers=self.headers, timeout=120), "return the result").json()

    def cancel(self, info: dict) -> None:
        url = info.get("cancel_url")
        if url:
            try:
                self.session.put(url, headers=self.headers, timeout=30)
            except Exception:
                pass

    def run(self, endpoint_id: str, arguments: dict, *, on_status: Callable[[str, int | None], None] | None = None,
            should_stop: Callable[[], bool] | None = None) -> dict:
        """Submit, poll until COMPLETED and return the model's output. Cancels on interrupt or timeout."""
        info = self.submit(endpoint_id, arguments)
        started = self.clock()
        while True:
            if should_stop and should_stop():
                self.cancel(info)
                raise Interrupted("Interrupted: the request was cancelled at fal.")
            state = self.status(info)
            status = state.get("status")
            if on_status:
                on_status(status, state.get("queue_position"))
            if status == "COMPLETED":
                if state.get("error"):
                    kind = f" ({state['error_type']})" if state.get("error_type") else ""
                    raise CloudError(f"fal could not run the model{kind}: {state['error']}")
                return self.result(info)
            if self.clock() - started > self.timeout:
                self.cancel(info)
                raise CloudError(f"No result after {int(self.timeout)} s; the request was cancelled at fal.")
            self.sleep(self.poll_interval)

    def download(self, url: str) -> bytes:
        if url.startswith("data:"):
            return base64.b64decode(url.split(",", 1)[1])
        r = self.session.get(url, headers={"User-Agent": USER_AGENT}, timeout=600)
        return _check(r, "send the result").content


def output_images(result: dict, plural: str = "images", single: str = "image") -> list[dict]:
    """The pictures in a model's output: an `images` list, or a single `image` object."""
    images = result.get(plural)
    if isinstance(images, list):
        return [i for i in images if isinstance(i, dict) and i.get("url")]
    image = result.get(single)
    if isinstance(image, dict) and image.get("url"):
        return [image]
    return []


def output_videos(result: dict) -> list[dict]:
    """The videos in a model's output: a `video` object, or a `videos` list."""
    return output_images(result, "videos", "video")
