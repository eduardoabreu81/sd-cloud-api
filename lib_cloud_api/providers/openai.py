"""OpenAI Images API: the GPT Image models. txt2img posts to /v1/images/generations; with pictures, the JSON form of
/v1/images/edits (images as data URLs, up to 16, and an optional mask that applies to the first picture).

Docs (checked 20-12-2026): https://developers.openai.com/api/docs/guides/image-generation and the images reference.
No seed; pictures come back as base64. Billed by tokens, so there is no per-image price to estimate.
The catalog is written by hand in tools/manual_catalogs.py.
"""

from __future__ import annotations

import math

from .. import http
from .base import Provider, Result, require_images, wire_args

API = "https://api.openai.com"
LABEL = "OpenAI"
MIN_PIXELS, MAX_PIXELS, MAX_EDGE, STEP = 655_360, 8_294_400, 3840, 16


def snap_size(width: int, height: int) -> tuple[int, int]:
    """The nearest size GPT Image 2.5 and later accept: edges multiple of 16 and at most 3840, shape between 1:3
    and 3:1, area between 655,360 and 8,294,400 pixels."""
    ratio = min(3.0, max(1 / 3, width / height))
    area = min(MAX_PIXELS, max(MIN_PIXELS, width * height))
    w = math.sqrt(area * ratio)
    h = w / ratio
    scale = min(1.0, MAX_EDGE / max(w, h))
    w, h = w * scale, h * scale
    w, h = max(STEP, round(w / STEP) * STEP), max(STEP, round(h / STEP) * STEP)
    while w > 3 * h:
        w -= STEP
    while h > 3 * w:
        h -= STEP
    while w * h < MIN_PIXELS:  # grow the short side first: the shape only gets closer to square
        if w <= h:
            w += STEP
        else:
            h += STEP
    while w * h > MAX_PIXELS or max(w, h) > MAX_EDGE:
        if w >= h:
            w -= STEP
        else:
            h -= STEP
    return int(w), int(h)


class Client:
    def __init__(self, key: str, timeout: float, session=None):
        self.session = session or http.session()
        self.headers = {"Authorization": f"Bearer {key.strip()}", "User-Agent": http.USER_AGENT}
        self.timeout = timeout
        self.root = http.base_url("openai", API)

    @staticmethod
    def request(model: dict, args: dict) -> tuple[str, dict]:
        args = dict(args)
        size = args.get("image_size")
        sized = next((i for i in model.get("inputs", []) if i["name"] == "image_size"), {})
        if isinstance(size, dict) and sized.get("snap") == "openai":
            args["image_size"] = dict(zip(("width", "height"), snap_size(size["width"], size["height"])))
        body = wire_args(model, args)
        body["model"] = model.get("api_model", model["endpoint_id"])
        pictures = body.pop("images", None)
        mask = body.pop("mask", None)
        if not pictures:
            return "/v1/images/generations", body
        pictures = pictures if isinstance(pictures, list) else [pictures]
        body["images"] = [{"image_url": u} for u in pictures]
        if mask:
            body["mask"] = {"image_url": mask}
        return "/v1/images/edits", body

    def run(self, model: dict, args: dict, *, on_status=None, should_stop=None) -> Result:
        path, body = self.request(model, args)
        if on_status:
            on_status("running", None)
        response = http.blocking(
            lambda: self.session.post(f"{self.root}{path}", json=body, headers=self.headers, timeout=self.timeout),
            should_stop, what=LABEL)
        answer = http.check(response, LABEL, "generate", {
            400: "OpenAI rejected the request (400): {detail}",
            403: "OpenAI refused the request (403): {detail}. GPT Image may need your organization verified.",
            429: "OpenAI refused the request (429): {detail}"}).json()
        images = [http.decode_b64(d["b64_json"]) for d in answer.get("data") or [] if d.get("b64_json")]
        usage = answer.get("usage") or {}
        note = f"OpenAI used {usage['output_tokens']} output tokens" if usage.get("output_tokens") else ""
        return Result(images=require_images(images, model.get("title", model["endpoint_id"])), note=note)


PROVIDER = Provider(
    id="openai", label=LABEL, key_setting="cloud_api_openai_key", env=("OPENAI_API_KEY",), catalog="bundled",
    refresh=False, key_for_catalog=False, site="https://developers.openai.com/api/docs/pricing",
    make_client=lambda key, timeout: Client(key, timeout),
    price_note="OpenAI bills GPT Image by tokens and publishes no per-image price; see its pricing page.")
