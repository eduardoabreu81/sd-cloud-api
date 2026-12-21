"""WaveSpeedAI: GET /api/v3/models lists every model with its request schema and base price (the key is needed even
to list); POST /api/v3/{model_id} submits and GET /api/v3/predictions/{id}/result reports.

Docs (checked 20-12-2026): https://wavespeed.ai/docs (list-models, submit-task, get-result, upload-files-api).
Pictures go up through the upload API and the model gets the download URL (kept 7 days). There is no cancel: an
interrupted request may still finish and be charged.
"""

from __future__ import annotations

import re
import time

from .. import http
from ..errors import CloudError, Interrupted
from .base import Provider, Result, media_fields, result_from, wire_args
from .schema import convert, is_video_category, rename, tabs_for

API = "https://api.wavespeed.ai"
LABEL = "WaveSpeed"
KINDS = {"text-to-image", "image-to-image", "text-to-video", "image-to-video"}
DROP = {"enable_sync_mode", "enable_base64_output", "webhook", "standard_webhook"}
RUNNING = {"created", "processing", "queued", "pending", "starting"}
FAILED = {"failed", "cancelled", "canceled", "timeout", "deleted"}
HINTS = {400: "WaveSpeed rejected the request (400): {detail}",
         403: "WaveSpeed refused the request (403): {detail}. Check the key's role and IP allowlist."}


def _envelope(response, action: str) -> dict:
    body = http.check(response, LABEL, action, HINTS).json() or {}
    code = body.get("code")
    if isinstance(code, int) and code >= 400:
        raise CloudError(f"WaveSpeed could not {action} ({code}): {body.get('message', '')}".strip())
    data = body.get("data", body)
    return data if isinstance(data, dict) else {"items": data}


# ---- catalog ----

def readable_title(model_id: str) -> str:
    """'wavespeed-ai/flux-2-klein-4b/text-to-image' -> 'Flux 2 Klein 4B'. The list API gives the
    model id again as its name, which reads badly in the dropdown."""
    parts = [p for p in model_id.split("/")[1:] if p not in ("text-to-image", "image-to-image")] or [model_id]
    words = " ".join(parts).replace("-", " ").replace("_", " ").split()
    def word(w):
        if re.fullmatch(r"\d+p", w, re.I):      # 480p
            return w.lower()
        if re.fullmatch(r"\d+[a-z]|[a-z]2[a-z]", w, re.I):  # 4B, T2V, I2V
            return w.upper()
        return w[:1].upper() + w[1:]

    return " ".join(word(w) for w in words)


def _title(entry: dict, model_id: str) -> str:
    name = str(entry.get("name") or "").strip()
    return name if name and name != model_id and "/" not in name else readable_title(model_id)


def normalize(entry: dict) -> dict | None:
    if entry.get("type") not in KINDS:
        return None
    schemas = (entry.get("api_schema") or {}).get("api_schemas") or []
    run = next((s for s in schemas if s.get("type") == "model_run"), schemas[0] if schemas else {})
    schema = run.get("request_schema") or {}
    required = set(schema.get("required") or [])
    inputs = []
    for name, prop in (schema.get("properties") or {}).items():
        if name in DROP or not isinstance(prop, dict):
            continue
        if name == "size" and prop.get("type", "string") == "string":
            choices = [c for c in prop.get("enum") or [] if "*" in str(c) or "x" in str(c).lower()]
            inp = ({"name": "image_size", "type": "enum", "enum": choices, "wire": "size"} if choices else
                   {"name": "image_size", "type": "object", "has_custom_size": True, "wire": "size",
                    "wire_format": "star"})
            if prop.get("default"):
                inp["default"] = prop["default"]
            inputs.append(inp)
            continue
        inputs.append(convert(name, prop, name in required))
    inputs = rename(inputs)
    model_id = entry["model_id"]
    price = entry.get("base_price")
    model = {"endpoint_id": model_id, "title": _title(entry, model_id), "lab": model_id.split("/")[0],
             "category": entry["type"], "tabs": tabs_for(entry["type"], inputs),
             "description": " ".join(str(entry.get("description") or "").split())[:300], "inputs": inputs}
    video = is_video_category(entry["type"])
    if video:
        model["output"] = "video"
    if isinstance(price, (int, float)) and price > 0:
        if video:  # for video the base price is per second (checked against the balance, 21-12-2026)
            model["pricing"] = f"${price} per second of video (WaveSpeed base price; options can change it)"
            model["price"] = {"kind": "per_second", "usd": float(price)}
        else:
            model["pricing"] = f"${price} base price per run (WaveSpeed; options can change it)"
            model["price"] = {"kind": "image", "usd": float(price)}
    return model


def fetch(key: str | None, session=None) -> dict:
    session = session or http.session()
    root = http.base_url("wavespeed", API)
    headers = {"Authorization": f"Bearer {key}", "User-Agent": http.USER_AGENT}
    data = _envelope(session.get(f"{root}/api/v3/models", headers=headers, timeout=90), "list its models")
    entries = data.get("items", data) if isinstance(data, dict) else data
    models = [m for m in (normalize(e) for e in entries if isinstance(e, dict) and e.get("model_id")) if m]
    return {"version": 1, "provider": "wavespeed", "built_at": http.utc_now(), "source": f"{API}/api/v3/models",
            "model_count": len(models), "models": models}


# ---- generation ----

class Client:
    def __init__(self, key: str, timeout: float, session=None, *, poll_interval: float = 2.0, sleep=time.sleep,
                 clock=time.monotonic):
        self.session = session or http.session()
        self.headers = {"Authorization": f"Bearer {key.strip()}", "User-Agent": http.USER_AGENT}
        self.root = http.base_url("wavespeed", API)
        self.timeout, self.poll_interval, self.sleep, self.clock = timeout, poll_interval, sleep, clock
        self._uploaded: dict = {}

    def upload(self, uri: str) -> str:
        if uri in self._uploaded:
            return self._uploaded[uri]
        mime, data = http.split_data_uri(uri)
        ext = mime.split("/")[-1].replace("jpeg", "jpg")
        ticket = _envelope(self.session.post(
            f"{self.root}/api/v3/media/uploads", headers=self.headers, timeout=60,
            json={"filename": f"picture.{ext}", "size": len(data), "content_type": mime}), "accept the picture")
        upload = ticket.get("upload") or {}
        put = self.session.request(upload.get("method", "PUT"), upload["url"], data=data,
                                   headers=upload.get("headers") or {"Content-Type": mime}, timeout=180)
        http.check(put, LABEL, "store the picture")
        self._uploaded[uri] = ticket["download_url"]
        return ticket["download_url"]

    def body(self, model: dict, args: dict) -> dict:
        args = dict(args)
        for name in media_fields(model):
            value = args.get(name)
            if isinstance(value, list):
                args[name] = [self.upload(v) if http.is_data_uri(v) else v for v in value]
            elif http.is_data_uri(value):
                args[name] = self.upload(value)
        return wire_args(model, args)

    def run(self, model: dict, args: dict, *, on_status=None, should_stop=None) -> Result:
        title = model.get("title", model["endpoint_id"])
        body = self.body(model, args)
        task = _envelope(self.session.post(f"{self.root}/api/v3/{model['endpoint_id']}", json=body,
                                           headers=self.headers, timeout=120), "accept the request")
        if not task.get("id"):
            raise CloudError("WaveSpeed accepted the request but sent no task id.")
        url = (task.get("urls") or {}).get("get") or f"{self.root}/api/v3/predictions/{task['id']}/result"
        started = self.clock()
        while True:
            if should_stop and should_stop():
                raise Interrupted("Interrupted: stopped waiting. WaveSpeed has no cancel, so the request may still "
                                  "finish and be charged.")
            state = _envelope(self.session.get(url, headers=self.headers, timeout=60), "report the status")
            status = str(state.get("status", "")).lower()
            if status == "completed":
                break
            if status in FAILED:
                raise CloudError(f"WaveSpeed could not run {title} ({status}): {state.get('error') or 'no details'}")
            if on_status:
                on_status("queued" if status in ("created", "queued", "pending") else "running", None)
            if self.clock() - started > self.timeout:
                raise CloudError(f"No result after {int(self.timeout)} s. WaveSpeed has no cancel, so the request "
                                 "may still finish and be charged.")
            self.sleep(self.poll_interval)
        if on_status:
            on_status("downloading", None)
        files = []
        for item in state.get("outputs") or []:
            link = item.get("url") if isinstance(item, dict) else item
            if not isinstance(link, str):
                continue
            if http.is_data_uri(link):
                files.append(http.split_data_uri(link)[1])
            else:
                r = self.session.get(link, headers={"User-Agent": http.USER_AGENT}, timeout=600)
                files.append(http.check(r, LABEL, "send the result").content)
        return result_from(model, files, title)


PROVIDER = Provider(
    id="wavespeed", label=LABEL, key_setting="cloud_api_wavespeed_key", env=("WAVESPEED_API_KEY",),
    catalog="remote", refresh=True, key_for_catalog=True, site="https://wavespeed.ai/models",
    make_client=lambda key, timeout: Client(key, timeout), fetch=fetch,
    price_note="WaveSpeed lists no base price for this model; check its model page.", video=True)
