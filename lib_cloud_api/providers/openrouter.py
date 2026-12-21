"""OpenRouter: one key for many labs' image models, through POST /api/v1/images (synchronous).

Catalog: GET /api/v1/images/models lists each model's supported_parameters (enum, range or boolean descriptors)
and GET /api/v1/images/models/{id}/endpoints its prices; both answer without a key. Docs:
https://openrouter.ai/docs/guides/overview/multimodal/image-generation.md
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .. import http
from .base import Provider, Result, require_images, wire_args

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

    def run(self, model: dict, args: dict, *, on_status=None, should_stop=None) -> Result:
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
    price_note="OpenRouter lists no per-image price for this model (it bills by tokens); check its model page.")
