"""OpenRouter: one key for many labs' image and video models.

Pictures: POST /api/v1/images (synchronous). Catalog: GET /api/v1/images/models lists each model's
supported_parameters (enum, range or boolean descriptors) and GET /api/v1/images/models/{id}/endpoints its prices;
both answer without a key. Docs: https://openrouter.ai/docs/guides/overview/multimodal/image-generation.md

Videos: POST /api/v1/videos answers 202 with a job id; GET /api/v1/videos/{id} reports pending, in_progress,
completed, failed, cancelled or expired; the clip comes from the job's unsigned_urls with the key. There is no
cancel. GET /api/v1/videos/models (no key) lists durations, resolutions, aspect ratios, frame images and
pricing_skus per second. Docs (checked 21-12-2026): https://openrouter.ai/docs/api-reference/videos
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor

from .. import http
from ..errors import CloudError, Interrupted
from .base import Provider, Result, is_video, require_images, result_from, wire_args

API = "https://openrouter.ai"
LABEL = "OpenRouter"
SOURCE = "https://openrouter.ai/api/v1/images/models"
HEADERS = {"User-Agent": http.USER_AGENT, "HTTP-Referer": "https://github.com/eduardoabreu81/sd-cloud-api",
           "X-OpenRouter-Title": "sd-cloud-api"}
DROP = frozenset({"stream", "frame_count", "frame_duration_ms", "markup", "image_edit_details"})


# ---- catalog ----

def _field(name: str, desc: dict) -> dict | None:
    kind = desc.get("type")
    if kind == "enum":
        return {"name": name, "type": "enum", "enum": [str(v) for v in desc.get("values") or []]}
    if kind == "range":
        out = {"name": name, "type": "integer"}
        for key in ("min", "max"):
            if isinstance(desc.get(key), (int, float)):
                out[key] = desc[key]
        return out
    if kind == "boolean":
        return {"name": name, "type": "boolean"}
    return None


def price_from_endpoint(pricing: list) -> tuple[dict | None, str]:
    """(price dict for pricing.estimate, readable note) from an endpoint's pricing lines."""
    lines = [p for p in pricing or [] if p.get("billable") == "output_image"]
    if not lines:
        return None, ""
    unit = lines[0].get("unit")
    if unit == "token":
        cost = lines[0].get("cost_usd") or 0
        return None, f"${cost * 1e6:.2f} per million output image tokens (billed by tokens; no estimate)"
    if unit == "megapixel":
        return {"kind": "mp", "usd": float(lines[0]["cost_usd"]), "mult": {}}, f"${lines[0]['cost_usd']} per megapixel"
    if unit == "request":
        return {"kind": "call", "usd": float(lines[0]["cost_usd"])}, f"${lines[0]['cost_usd']} per request"
    if len(lines) == 1 and not lines[0].get("variant"):
        return {"kind": "image", "usd": float(lines[0]["cost_usd"])}, f"${lines[0]['cost_usd']} per image"
    table = [[[t for t in str(p.get("variant") or "").lower().split("_") if t], float(p["cost_usd"])] for p in lines]
    note = ", ".join(f"${usd} {' '.join(tags) or 'base'}" for tags, usd in table)
    return {"kind": "by_tags", "usd": table}, f"Per image: {note}"


def normalize(entry: dict, endpoints: list | None = None) -> dict:
    params = dict(entry.get("supported_parameters") or {})
    refs = params.pop("input_references", None) or {}
    ref_min, ref_max = int(refs.get("min") or 0), int(refs.get("max") or 0)
    inputs = [{"name": "prompt", "type": "string", "required": ref_min == 0, "multiline": True}]
    if ref_max > 0:
        inputs.append({"name": "image_urls", "type": "array", "media_kind": "image", "is_list": True,
                       "required": ref_min >= 1, "min": ref_min, "max": ref_max, "wire": "input_references",
                       "description": f"Reference pictures ({ref_min} to {ref_max})"})
    size = params.pop("size", None)
    if size and "aspect_ratio" not in params and "resolution" not in params:
        inputs.append({"name": "image_size", "type": "object", "has_custom_size": True, "wire": "size",
                       "wire_format": "x"})
    n = params.pop("n", None)
    if n:
        inputs.append({"name": "num_images", "type": "integer", "min": int(n.get("min") or 1),
                       "max": int(n.get("max") or 1), "wire": "n"})
    for name, desc in params.items():
        if name in DROP:
            continue
        if name == "seed":  # its descriptor only says the endpoint takes one
            inputs.append({"name": "seed", "type": "integer"})
            continue
        inp = _field(name, desc)
        if inp:
            inputs.append(inp)
    name = entry.get("name") or entry["id"]
    lab, _, title = name.partition(": ") if ": " in name else ("", "", name)
    model = {"endpoint_id": entry["id"], "title": title, "lab": lab,
             "category": "image-to-image" if ref_min >= 1 else "text-to-image",
             "tabs": [t for t, ok in (("txt2img", ref_min == 0), ("img2img", ref_max > 0)) if ok],
             "description": (entry.get("description") or "")[:300], "inputs": inputs}
    if endpoints:
        price, note = price_from_endpoint(endpoints[0].get("pricing"))
        model["pricing"] = note
        if price:
            model["price"] = price
        model["routed_by"] = endpoints[0].get("provider_name") or ""
    return model


def video_price(skus: dict) -> tuple[dict | None, str]:
    """(per-second price, note) from a video model's pricing_skus, e.g. {"video_output_seconds_720p": "0.08",
    "duration_seconds_with_audio": "0.4", "cents_per_second_output_high_1080p": "22"}. Prices in cents are turned
    into dollars. Lines for inputs, references and long clips do not apply to a plain generation and are left out;
    token prices give no estimate."""
    rates = []
    for name, value in (skus or {}).items():
        key = name.lower()
        if "second" not in key or any(word in key for word in ("input", "reference", "long_")):
            continue
        try:
            usd = float(value) / (100 if key.startswith("cents") else 1)
        except (TypeError, ValueError):
            continue
        tags = re.findall(r"(\d{3,4}p|\dk)", key)
        tags += [q for q in ("low", "high") if f"_{q}_" in f"_{key}_"]
        if "without_audio" in key or "no_audio" in key:
            tags.append("no audio")
        elif "with_audio" in key or key.endswith("_audio"):
            tags.append("audio")
        rates.append([tags, round(usd, 6)])
    if not rates:
        return None, ""
    note = ", ".join(f"${usd:g}/s" + (f" {' '.join(tags)}" if tags else "") for tags, usd in rates)
    return {"kind": "per_second", "rates": rates}, f"Per second of video: {note}"


def normalize_video(entry: dict) -> dict | None:
    required = {str(m).lower() for m in entry.get("required_input_modalities") or []}
    tasks = entry.get("supported_tasks") or ["generate"]
    if "generate" not in tasks or required & {"video", "audio"}:
        return None  # edits, extensions and talking avatars need inputs Forge does not have
    frames = set(entry.get("supported_frame_images") or [])
    modalities = {str((m or {}).get("type", m)).lower() for m in entry.get("input_modalities") or []}
    inputs = [{"name": "prompt", "type": "string", "required": "text" in required or not required, "multiline": True}]
    if "first_frame" in frames:
        inputs.append({"name": "image_url", "type": "string", "media_kind": "image", "wire": "first_frame",
                       "required": "image" in required, "description": "First frame of the clip"})
    elif "image" in modalities:
        inputs.append({"name": "reference_image_urls", "type": "array", "media_kind": "image", "is_list": True,
                       "wire": "input_references", "required": "image" in required,
                       "description": "Reference pictures"})
    if "last_frame" in frames:
        inputs.append({"name": "last_frame", "type": "string", "media_kind": "image", "wire": "last_frame",
                       "description": "Last frame of the clip"})
    if entry.get("supported_aspect_ratios"):
        inputs.append({"name": "aspect_ratio", "type": "enum", "enum": [str(v) for v in entry["supported_aspect_ratios"]]})
    if entry.get("supported_resolutions"):
        inp = {"name": "resolution", "type": "enum", "enum": [str(v) for v in entry["supported_resolutions"]]}
        if entry.get("default_resolution"):
            inp["default"] = str(entry["default_resolution"])
        inputs.append(inp)
    elif entry.get("supported_sizes"):
        inputs.append({"name": "image_size", "type": "enum", "enum": [str(v) for v in entry["supported_sizes"]],
                       "wire": "size"})
    durations = [d for d in entry.get("supported_durations") or [] if isinstance(d, (int, float))]
    if durations:
        inputs.append({"name": "duration", "type": "enum", "enum": durations, "default": min(durations, key=lambda d: abs(d - 5)),
                       "description": "Length of the clip in seconds"})
    if entry.get("generate_audio"):
        inputs.append({"name": "generate_audio", "type": "boolean", "default": True,
                       "description": "Generate a soundtrack with the clip"})
    if entry.get("seed"):
        inputs.append({"name": "seed", "type": "integer"})
    name = entry.get("name") or entry["id"]
    lab, _, title = name.partition(": ") if ": " in name else ("", "", name)
    image_needed = "image" in required
    model = {"endpoint_id": entry["id"], "title": title, "lab": lab, "output": "video",
             "category": "image-to-video" if image_needed else "text-to-video",
             "tabs": ["img2img"] if image_needed else (["txt2img", "img2img"] if "first_frame" in frames else ["txt2img"]),
             "description": (entry.get("description") or "")[:300], "inputs": inputs}
    price, note = video_price(entry.get("pricing_skus"))
    if note:
        model["pricing"] = note
    if price:
        model["price"] = price
    return model


def fetch(key: str | None, session=None) -> dict:
    session = session or http.session()
    headers = dict(HEADERS)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    root = http.base_url("openrouter", API)
    listing = http.check(session.get(f"{root}/api/v1/images/models", headers=headers, timeout=60), LABEL,
                         "list its models").json().get("data") or []
    listing = [m for m in listing if "image" in ((m.get("architecture") or {}).get("output_modalities") or [])]

    def endpoints(model):
        try:
            r = session.get(f"{root}/api/v1/images/models/{model['id']}/endpoints", headers=headers, timeout=60)
            return (r.json() or {}).get("endpoints") if r.status_code < 400 else None
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        priced = list(pool.map(endpoints, listing))
    models = [normalize(m, e) for m, e in zip(listing, priced)]
    videos = http.check(session.get(f"{root}/api/v1/videos/models", headers=headers, timeout=60), LABEL,
                        "list its video models").json().get("data") or []
    models += [m for m in (normalize_video(v) for v in videos if v.get("id")) if m]
    return {"version": 1, "provider": "openrouter", "built_at": http.utc_now(), "source": SOURCE,
            "model_count": len(models), "models": models}


# ---- generation ----

class Client:
    def __init__(self, key: str, timeout: float, session=None):
        self.session = session or http.session()
        self.headers = {**HEADERS, "Authorization": f"Bearer {key.strip()}"}
        self.timeout = timeout
        self.root = http.base_url("openrouter", API)

    def body(self, model: dict, args: dict) -> dict:
        body = wire_args(model, args)
        refs = body.pop("input_references", None)
        if refs:
            refs = refs if isinstance(refs, list) else [refs]
            body["input_references"] = [{"type": "image_url", "image_url": {"url": u}} for u in refs]
        if not body.get("prompt"):
            body.pop("prompt", None)
        body["model"] = model["endpoint_id"]
        body["response_format"] = "b64_json"
        return body

    def video_body(self, model: dict, args: dict) -> dict:
        body = wire_args(model, args)
        frames = []
        for kind in ("first_frame", "last_frame"):
            url = body.pop(kind, None)
            if url:
                frames.append({"type": "image_url", "image_url": {"url": url}, "frame_type": kind})
        if frames:
            body["frame_images"] = frames
        refs = body.pop("input_references", None)
        if refs:
            refs = refs if isinstance(refs, list) else [refs]
            body["input_references"] = [{"type": "image_url", "image_url": {"url": u}} for u in refs]
        if not body.get("prompt"):
            body.pop("prompt", None)
        body["model"] = model["endpoint_id"]
        return body

    def run_video(self, model: dict, args: dict, *, on_status=None, should_stop=None, poll: float = 6.0,
                  sleep=time.sleep, clock=time.monotonic) -> Result:
        title = model.get("title", model["endpoint_id"])
        hints = {402: "OpenRouter says the credit does not cover this video (402): {detail}. Add credits at "
                      "https://openrouter.ai/credits, or ask for a shorter or smaller clip.",
                 403: "OpenRouter or the model refused the request (403): {detail}"}
        job = http.check(self.session.post(f"{self.root}/api/v1/videos", json=self.video_body(model, args),
                                           headers=self.headers, timeout=120), LABEL, "accept the request",
                         hints).json()
        if not job.get("id"):
            raise CloudError("OpenRouter accepted the video request but sent no job id.")
        url = job.get("polling_url") or f"{self.root}/api/v1/videos/{job['id']}"
        started = clock()
        while job.get("status") not in ("completed", "failed", "cancelled", "expired"):
            if should_stop and should_stop():
                raise Interrupted("Interrupted: stopped waiting. OpenRouter has no cancel for videos, so the clip "
                                  "may still finish and be charged.")
            if clock() - started > self.timeout:
                raise CloudError(f"No video after {int(self.timeout)} s. OpenRouter has no cancel, so the clip may "
                                 "still finish and be charged.")
            if on_status:
                on_status("queued" if job.get("status") == "pending" else "running", None)
            sleep(poll)
            job = http.check(self.session.get(url, headers=self.headers, timeout=60), LABEL, "report the status",
                             hints).json()
        if job["status"] != "completed":
            raise CloudError(f"OpenRouter could not make the video ({job['status']}): {job.get('error') or 'no details'}")
        if on_status:
            on_status("downloading", None)
        links = job.get("unsigned_urls") or [f"{self.root}/api/v1/videos/{job['id']}/content?index=0"]
        files = [http.check(self.session.get(link, headers=self.headers, timeout=600), LABEL, "send the video").content
                 for link in links]
        cost = (job.get("usage") or {}).get("cost")
        return result_from(model, files, title,
                           note=f"OpenRouter charged ${cost:.4f}" if isinstance(cost, (int, float)) else "")

    def run(self, model: dict, args: dict, *, on_status=None, should_stop=None) -> Result:
        if is_video(model):
            return self.run_video(model, args, on_status=on_status, should_stop=should_stop)
        body = self.body(model, args)
        if on_status:
            on_status("running", None)
        title = model.get("title", model["endpoint_id"])
        response = http.blocking(
            lambda: self.session.post(f"{self.root}/api/v1/images", json=body, headers=self.headers,
                                      timeout=self.timeout), should_stop, what=LABEL)
        answer = http.check(response, LABEL, "generate", {
            402: "OpenRouter says the account has no credit left (402). Add credits at https://openrouter.ai/credits.",
            403: "OpenRouter or the model refused the request (403): {detail}"}).json()
        if on_status:
            on_status("downloading", None)
        images = []
        for item in answer.get("data") or []:
            if item.get("b64_json"):
                images.append(http.decode_b64(item["b64_json"]))
            elif item.get("url"):
                r = self.session.get(item["url"], headers={"User-Agent": http.USER_AGENT}, timeout=180)
                images.append(http.check(r, LABEL, "send the picture").content)
        cost = (answer.get("usage") or {}).get("cost")
        return Result(images=require_images(images, title),
                      note=f"OpenRouter charged ${cost:.4f}" if isinstance(cost, (int, float)) else "")


PROVIDER = Provider(
    id="openrouter", label=LABEL, key_setting="cloud_api_openrouter_key", env=("OPENROUTER_API_KEY",),
    catalog="bundled", refresh=True, key_for_catalog=False, site="https://openrouter.ai/models?output_modalities=image",
    make_client=lambda key, timeout: Client(key, timeout), fetch=fetch,
    price_note="OpenRouter lists no per-image price for this model (it bills by tokens); check its model page.", video=True)
