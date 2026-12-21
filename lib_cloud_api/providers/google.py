"""Google AI Studio (Gemini API), with an AI Studio key: the Nano Banana image models through generateContent and
the Gemini Omni Flash video model through interactions.

Docs (checked 20/21-12-2026): https://ai.google.dev/gemini-api/docs/image-generation, the generateContent reference
and https://aistudio.google.com/docs/omni. One picture per call; pictures go inline as base64 (20 MB per request in
all). Imagen and Veo are shut down in this API. Omni answers synchronously with the clip as base64 in
steps[].content[]. The catalog is written by hand in tools/manual_catalogs.py.
"""

from __future__ import annotations

from .. import http
from ..errors import CloudError
from .base import Provider, Result, is_video, result_from, wire_args

API = "https://generativelanguage.googleapis.com"
LABEL = "Google AI Studio"
IMAGE_CONFIG = {"aspect_ratio": "aspectRatio", "resolution": "imageSize", "background": "background",
                "task": "task", "aspectRatio": "aspectRatio", "imageSize": "imageSize"}
GENERATION = {"seed", "temperature", "topP", "topK", "top_p", "top_k", "candidateCount"}
BLOCKED = {"IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "PROHIBITED_CONTENT", "SAFETY"}


class Client:
    def __init__(self, key: str, timeout: float, session=None):
        self.session = session or http.session()
        self.headers = {"x-goog-api-key": key.strip(), "User-Agent": http.USER_AGENT}
        self.timeout = timeout
        self.root = http.base_url("google", API)

    @staticmethod
    def body(model: dict, args: dict) -> dict:
        args = wire_args(model, args)
        parts = [{"text": args.pop("prompt", "")}]
        pictures = args.pop("image_urls", None) or []
        for uri in pictures if isinstance(pictures, list) else [pictures]:
            if not http.is_data_uri(uri):
                raise CloudError("Google AI Studio takes pictures inline only; this one is a web address.")
            mime, data = http.split_data_uri(uri)
            parts.append({"inline_data": {"mime_type": mime, "data": http.b64(data)}})
        image_config, generation = {}, {"responseModalities": ["TEXT", "IMAGE"]}
        for name, value in args.items():
            if name in IMAGE_CONFIG:
                image_config[IMAGE_CONFIG[name]] = value
            elif name in GENERATION:
                generation[{"top_p": "topP", "top_k": "topK"}.get(name, name)] = value
        if image_config:
            generation["imageConfig"] = image_config
        return {"contents": [{"role": "user", "parts": parts}], "generationConfig": generation}

    @staticmethod
    def video_body(model: dict, args: dict) -> dict:
        args = wire_args(model, args)
        content = [{"type": "text", "text": args.pop("prompt", "")}]
        for name in ("image_url", "last_frame"):
            uri = args.pop(name, None)
            if not uri:
                continue
            if not http.is_data_uri(uri):
                raise CloudError("Google AI Studio takes pictures inline only; this one is a web address.")
            mime, data = http.split_data_uri(uri)
            content.append({"type": "image", "data": http.b64(data), "mime_type": mime})
        response = {"type": "video"}
        for name in ("aspect_ratio", "resolution"):
            if args.get(name):
                response[name] = str(args[name])
        if args.get("duration") is not None:
            response["duration"] = f"{int(float(str(args['duration']).rstrip('s')))}s"
        return {"model": model["endpoint_id"], "input": content if len(content) > 1 else content[0]["text"],
                "response_format": response, "stream": False, "background": False, "store": False}

    def run_video(self, model: dict, args: dict, *, on_status=None, should_stop=None) -> Result:
        body = self.video_body(model, args)
        title = model.get("title", model["endpoint_id"])
        if on_status:
            on_status("running", None)
        response = http.blocking(lambda: self.session.post(f"{self.root}/v1beta/interactions", json=body,
                                                           headers=self.headers, timeout=self.timeout),
                                 should_stop, what=LABEL)
        answer = http.check(response, LABEL, "generate", {
            400: "Google AI Studio rejected the request (400): {detail}",
            403: "Google AI Studio refused the key (403): {detail}. Check the key and that the Gemini API is on.",
            429: "Google AI Studio quota reached (429). Gemini Omni has no free tier: turn on billing for the key's "
                 "project (aistudio.google.com, Billing). Google says: {detail}"}).json()
        return result_from(model, read_videos(answer), title)

    def run(self, model: dict, args: dict, *, on_status=None, should_stop=None) -> Result:
        if is_video(model):
            return self.run_video(model, args, on_status=on_status, should_stop=should_stop)
        body = self.body(model, args)
        title = model.get("title", model["endpoint_id"])
        if on_status:
            on_status("running", None)
        url = f"{self.root}/v1beta/models/{model['endpoint_id']}:generateContent"
        response = http.blocking(lambda: self.session.post(url, json=body, headers=self.headers, timeout=self.timeout),
                                 should_stop, what=LABEL)
        answer = http.check(response, LABEL, "generate", {
            400: "Google AI Studio rejected the request (400): {detail}",
            403: "Google AI Studio refused the key (403): {detail}. Check the key and that the Gemini API is on.",
            429: "Google AI Studio quota reached (429). Image models usually need billing turned on for the key's "
                 "project (aistudio.google.com, Billing). Google says: {detail}"}).json()
        return Result(images=read_images(answer, title), seed=body["generationConfig"].get("seed"))


def read_images(answer: dict, title: str) -> list:
    images, texts, reasons = [], [], []
    for candidate in answer.get("candidates") or []:
        if candidate.get("finishReason") not in (None, "STOP"):
            reasons.append(candidate["finishReason"])
        for part in (candidate.get("content") or {}).get("parts") or []:
            data = part.get("inlineData") or part.get("inline_data")
            if data and data.get("data") and str(data.get("mimeType", data.get("mime_type", "image"))).startswith("image"):
                images.append(http.decode_b64(data["data"]))
            elif part.get("text") and not part.get("thought"):
                texts.append(part["text"].strip())
    if images:
        return images
    block = (answer.get("promptFeedback") or {}).get("blockReason")
    if block:
        reasons.append(block)
    why = ", ".join(dict.fromkeys(reasons))
    if set(reasons) & BLOCKED:
        lead = f"Google's safety filter blocked this picture ({why}). Rephrase the prompt."
    else:
        lead = f"{title} answered without a picture" + (f" ({why})." if why else ".")
    said = " ".join(texts)[:300]
    raise CloudError(f"{lead} {('The model said: ' + said) if said else ''}".strip())


def read_videos(answer: dict) -> list:
    """Every base64 video in an interactions answer (steps[].content[] items of type video, or a top-level output)."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            kind = str(node.get("type", "")).lower()
            mime = str(node.get("mime_type", node.get("mimeType", "")))
            if node.get("data") and (kind == "video" or mime.startswith("video")):
                found.append(http.decode_b64(node["data"]))
                return
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(answer)
    return found


PROVIDER = Provider(
    id="google", label=LABEL, key_setting="cloud_api_google_key", env=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    catalog="bundled", refresh=False, key_for_catalog=False, site="https://ai.google.dev/gemini-api/docs/pricing",
    make_client=lambda key, timeout: Client(key, timeout),
    price_note="Google's pricing page has no per-image price this extension knows for this model.", video=True)
