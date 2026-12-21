#!/usr/bin/env python3
"""Build data/fal_catalog.json: the fal.ai image and video models this extension offers.

The source is the model registry published by ComfyUI-fal-API
(https://github.com/gokayfem/ComfyUI-fal-API, Apache-2.0), which distills the fal.ai
catalog and each endpoint's OpenAPI schema into one JSON file and refreshes it daily.
This script keeps the live text-to-image and image-to-image models, marks the ones
that project features, and drops what the extension does not use.

Stdlib only. Usage:

    python tools/build_catalog.py
    python tools/build_catalog.py --registry path/to/fal_registry.json --featured path/to/featured_models.json
"""

import argparse
import datetime as dt
import json
import os
import urllib.request

REPO_RAW = "https://raw.githubusercontent.com/gokayfem/ComfyUI-fal-API/main/data/"
REGISTRY_URL = REPO_RAW + "fal_registry.json"
FEATURED_URL = REPO_RAW + "featured_models.json"
CATEGORIES = ("text-to-image", "image-to-image", "text-to-video", "image-to-video")
OUTPUTS = {"text-to-image": ("images", "image"), "image-to-image": ("images", "image"),
           "text-to-video": ("video",), "image-to-video": ("video",)}
MODEL_KEYS = ("endpoint_id", "title", "category", "lab", "family", "description", "pricing", "published_at")
INPUT_KEYS = ("name", "type", "required", "default", "enum", "min", "max", "description", "media_kind",
              "is_list", "multiline", "has_custom_size", "suggestions")
MAX_MODEL_DESCRIPTION = 300
MAX_INPUT_DESCRIPTION = 200


def load(source):
    if source.startswith(("http://", "https://")):
        request = urllib.request.Request(source, headers={"User-Agent": "sd-cloud-api-catalog-builder/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    with open(source, encoding="utf-8") as handle:
        return json.load(handle)


def trim(text, limit):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def keep(value):
    """Drop keys that carry nothing: None, False, empty strings and empty lists."""
    return value is not None and value is not False and value != "" and value != []


def compact_input(raw):
    out = {}
    for key in INPUT_KEYS:
        value = raw.get(key)
        if key == "description" and value:
            value = trim(value, MAX_INPUT_DESCRIPTION)
        if keep(value):
            out[key] = value
    return out


def compact_model(raw, featured):
    out = {}
    for key in MODEL_KEYS:
        value = raw.get(key)
        if key == "description" and value:
            value = trim(value, MAX_MODEL_DESCRIPTION)
        if keep(value):
            out[key] = value
    if raw["endpoint_id"] in featured:
        out["featured"] = True
    if raw.get("category", "").endswith("-to-video"):
        out["output"] = "video"
    out["inputs"] = [compact_input(i) for i in raw.get("inputs", []) if i.get("name")]
    return out


def build(registry, featured_doc):
    featured = {str(e.get("endpoint_id")) for e in (featured_doc or {}).get("featured", []) if isinstance(e, dict)}
    models = [
        compact_model(m, featured)
        for m in registry.get("models", [])
        if m.get("category") in CATEGORIES
        and not m.get("deprecated")
        and m.get("output_kind") in OUTPUTS[m["category"]]
        and m.get("endpoint_id")
    ]
    models.sort(key=lambda m: m["endpoint_id"])
    return {
        "version": 1,
        "provider": "fal",
        "built_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "https://github.com/gokayfem/ComfyUI-fal-API (data/fal_registry.json, Apache-2.0)",
        "model_count": len(models),
        "models": models,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registry", default=REGISTRY_URL, help="registry JSON: URL or file")
    parser.add_argument("--featured", default=FEATURED_URL, help="featured models JSON: URL or file")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data", "fal_catalog.json"))
    args = parser.parse_args()

    catalog = build(load(args.registry), load(args.featured))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(catalog, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
    by_category = {}
    for model in catalog["models"]:
        by_category[model["category"]] = by_category.get(model["category"], 0) + 1
    print(f"{catalog['model_count']} models {by_category} -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
