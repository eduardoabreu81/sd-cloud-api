"""Replicate: the text-to-image and image-editing collections, with each model's OpenAPI input schema. Every call
needs the token, listing included, so the catalog is downloaded with it into cache/.

Docs (checked 20-12-2026): https://replicate.com/docs/reference/http. Official models run through
/v1/models/{owner}/{name}/predictions, the others through /v1/predictions with the latest version. Small pictures
go as data URLs; larger ones through POST /v1/files. Replicate publishes no prices through its API.
"""

from __future__ import annotations

import time

from .. import http
from ..errors import CloudError, Interrupted
from .base import Provider, Result, media_fields, result_from, wire_args
from .schema import convert, is_video_category, rename, tabs_for

API = "https://api.replicate.com"
LABEL = "Replicate"
COLLECTIONS = {"text-to-image": "text-to-image", "image-editing": "image-to-image", "text-to-video": "text-to-video",
               "image-to-video": "image-to-video"}
DATA_URI_LIMIT = 256 * 1024
HINTS = {402: "Replicate says the account has no credit left (402): {detail}. Add credit at "
              "https://replicate.com/account/billing.",
         422: "The model rejected the input (422): {detail}"}


# ---- catalog ----

def _schema(model: dict) -> dict:
    return ((model.get("latest_version") or {}).get("openapi_schema") or {}).get("components", {}).get("schemas", {})


def _makes_pictures(schemas: dict) -> bool:
    out = schemas.get("Output") or {}
    items = out.get("items") or {}
    return out.get("format") == "uri" or items.get("format") == "uri" or out.get("type") in (None, "string", "array")


def normalize(model: dict, category: str) -> dict | None:
    schemas = _schema(model)
    spec = schemas.get("Input")
    if not spec or not _makes_pictures(schemas):
        return None

    def resolve(ref: str):
        return schemas.get(ref.rsplit("/", 1)[-1])

    required = set(spec.get("required") or [])
    props = sorted((spec.get("properties") or {}).items(), key=lambda kv: kv[1].get("x-order", 999))
    inputs = rename([convert(name, prop, name in required, resolve) for name, prop in props])
    endpoint = f"{model['owner']}/{model['name']}"
    official = bool(model.get("is_official"))
    out = {"endpoint_id": endpoint, "title": model["name"], "lab": model["owner"], "category": category,
            "tabs": tabs_for(category, inputs), "official": official,
            "version": (model.get("latest_version") or {}).get("id", ""),
            "description": " ".join(str(model.get("description") or "").split())[:300],
            "pricing": (f"Official model: priced per output on https://replicate.com/{endpoint}" if official else
                        f"Billed by GPU time; see https://replicate.com/{endpoint}"),
            "featured": official, "inputs": inputs}
    if is_video_category(category):
        out["output"] = "video"
    return out


def fetch(key: str | None, session=None) -> dict:
    session = session or http.session()
    root = http.base_url("replicate", API)
    headers = {"Authorization": f"Bearer {key}", "User-Agent": http.USER_AGENT}
    models: dict = {}
    for slug, category in COLLECTIONS.items():
        r = session.get(f"{root}/v1/collections/{slug}", headers=headers, timeout=90)
        for item in http.check(r, LABEL, "list its models", HINTS).json().get("models") or []:
            if not _schema(item):
                full = session.get(f"{root}/v1/models/{item['owner']}/{item['name']}", headers=headers, timeout=60)
                if full.status_code >= 400:
                    continue
                item = full.json()
            model = normalize(item, category)
            if model is None:
                continue
            known = models.get(model["endpoint_id"])
            if known:
                known["tabs"] = [t for t in ("txt2img", "img2img") if t in known["tabs"] or t in model["tabs"]]
            else:
                models[model["endpoint_id"]] = model
    listed = list(models.values())
    return {"version": 1, "provider": "replicate", "built_at": http.utc_now(), "source": f"{API}/v1/collections",
            "model_count": len(listed), "models": listed}


# ---- generation ----

class Client:
    def __init__(self, key: str, timeout: float, session=None, *, poll_interval: float = 1.0, sleep=time.sleep,
                 clock=time.monotonic):
        self.session = session or http.session()
        self.headers = {"Authorization": f"Bearer {key.strip()}", "User-Agent": http.USER_AGENT}
        self.root = http.base_url("replicate", API)
        self.timeout, self.poll_interval, self.sleep, self.clock = timeout, poll_interval, sleep, clock
        self._uploaded: dict = {}

    def upload(self, uri: str) -> str:
        if len(uri) <= DATA_URI_LIMIT:
            return uri
        if uri not in self._uploaded:
            mime, data = http.split_data_uri(uri)
            name = "picture." + mime.split("/")[-1].replace("jpeg", "jpg")
            r = self.session.post(f"{self.root}/v1/files", headers=self.headers, timeout=180,
                                  files={"content": (name, data, mime)}, data={"filename": name, "type": mime})
            self._uploaded[uri] = http.check(r, LABEL, "store the picture", HINTS).json()["urls"]["get"]
        return self._uploaded[uri]

    def body(self, model: dict, args: dict) -> tuple[str, dict]:
        args = dict(args)
        for name in media_fields(model):
            value = args.get(name)
            if isinstance(value, list):
                args[name] = [self.upload(v) if http.is_data_uri(v) else v for v in value]
            elif http.is_data_uri(value):
                args[name] = self.upload(value)
        payload = {"input": wire_args(model, args)}
        if model.get("official") or not model.get("version"):
            return f"{self.root}/v1/models/{model['endpoint_id']}/predictions", payload
        return f"{self.root}/v1/predictions", {"version": model["version"], **payload}

    def download(self, url: str) -> bytes:
        if http.is_data_uri(url):
            return http.split_data_uri(url)[1]
        headers = {"User-Agent": http.USER_AGENT}
        if url.startswith(self.root):  # files served by the API itself need the token
            headers["Authorization"] = self.headers["Authorization"]
        return http.check(self.session.get(url, headers=headers, timeout=600), LABEL, "send the result").content

    def run(self, model: dict, args: dict, *, on_status=None, should_stop=None) -> Result:
        title = model.get("title", model["endpoint_id"])
        url, payload = self.body(model, args)
        prediction = http.check(self.session.post(url, json=payload, headers=self.headers, timeout=120), LABEL,
                                "accept the request", HINTS).json()
        links = prediction.get("urls") or {}
        started = self.clock()
        while prediction.get("status") not in ("succeeded", "failed", "canceled", "aborted"):
            if should_stop and should_stop():
                self.cancel(links)
                raise Interrupted("Interrupted: the request was cancelled at Replicate.")
            if self.clock() - started > self.timeout:
                self.cancel(links)
                raise CloudError(f"No result after {int(self.timeout)} s; the request was cancelled at Replicate.")
            if on_status:
                on_status("queued" if prediction.get("status") == "starting" else "running", None)
            self.sleep(self.poll_interval)
            prediction = http.check(self.session.get(links["get"], headers=self.headers, timeout=60), LABEL,
                                    "report the status", HINTS).json()
        status = prediction.get("status")
        if status in ("canceled", "aborted"):
            raise Interrupted(f"The request was {status} at Replicate.")
        if status == "failed":
            raise CloudError(f"Replicate could not run {title}: {prediction.get('error') or 'no details'}")
        if on_status:
            on_status("downloading", None)
        output = prediction.get("output")
        urls = output if isinstance(output, list) else [output]
        return result_from(model, [self.download(u) for u in urls if isinstance(u, str)], title)

    def cancel(self, links: dict) -> None:
        if links.get("cancel"):
            try:
                self.session.post(links["cancel"], headers=self.headers, timeout=30)
            except Exception:
                pass


PROVIDER = Provider(
    id="replicate", label=LABEL, key_setting="cloud_api_replicate_key", env=("REPLICATE_API_TOKEN",),
    catalog="remote", refresh=True, key_for_catalog=True, site="https://replicate.com/collections/text-to-image",
    make_client=lambda key, timeout: Client(key, timeout), fetch=fetch,
    price_note="Replicate publishes no prices through its API; check the model page.", video=True)
