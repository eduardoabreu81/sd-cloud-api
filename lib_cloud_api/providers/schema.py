"""JSON Schema properties (WaveSpeed's request_schema, Replicate's OpenAPI Input) -> normalized inputs.

The well-known fields are renamed to the names lib_cloud_api/mapping.py fills from Forge's controls, keeping the
provider's own name in "wire". Fields whose name or format says picture become picture inputs; video and audio
fields are kept with their media kind, so the accordion lists them as not offered.
"""

from __future__ import annotations

import re

PICTURE = re.compile(r"(^|_)(image|images|img|mask|photo|picture|reference|ref)(_|s$|$)", re.I)
OTHER_MEDIA = re.compile(r"(^|_)(video|audio|music|voice|speech)(_|s$|$)", re.I)
SINGLE_PICTURE = {"image": "image_url", "input_image": "image_url", "init_image": "image_url",
                  "image_url": "image_url", "source_image": "image_url", "start_image": "image_url",
                  "first_frame": "image_url", "first_frame_image": "image_url", "start_image_url": "image_url",
                  "first_frame_url": "image_url"}
LIST_PICTURE = {"images": "image_urls", "input_images": "image_urls", "image_input": "image_urls",
                "image_urls": "image_urls", "image": "image_urls", "input_image": "image_urls",
                "reference_images": "reference_image_urls", "reference_image_urls": "reference_image_urls"}
MASKS = {"mask": "mask_url", "mask_image": "mask_url", "input_mask": "mask_url", "mask_url": "mask_url"}
RENAMES = {"num_outputs": "num_images", "prompt_strength": "strength", "guidance": "guidance_scale",
           "negative": "negative_prompt"}
INVERTED = {"disable_safety_checker": "enable_safety_checker"}
MAIN_PICTURES = ("image_url", "image_urls", "reference_image_urls", "reference_image_url")


def _type(prop: dict, resolve) -> tuple[dict, str | None]:
    """The property with $ref/allOf/anyOf resolved, and its JSON type."""
    merged = dict(prop)
    for key in ("allOf", "anyOf", "oneOf"):
        for part in prop.get(key) or []:
            target = resolve(part["$ref"]) if "$ref" in part and resolve else part
            if isinstance(target, dict) and target.get("type") != "null":
                merged = {**target, **{k: v for k, v in merged.items() if k not in ("allOf", "anyOf", "oneOf")}}
    if "$ref" in prop and resolve:
        merged = {**(resolve(prop["$ref"]) or {}), **{k: v for k, v in prop.items() if k != "$ref"}}
    kind = merged.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    return merged, kind


def convert(name: str, prop: dict, required: bool, resolve=None) -> dict:
    prop, kind = _type(prop, resolve)
    inp: dict = {"name": name}
    if required:
        inp["required"] = True
    if prop.get("description"):
        inp["description"] = " ".join(str(prop["description"]).split())[:200]
    if "default" in prop and prop["default"] is not None:
        inp["default"] = prop["default"]
    items = prop.get("items") or {}
    is_uri = prop.get("format") == "uri" or items.get("format") == "uri"
    if OTHER_MEDIA.search(name) and kind in ("string", "array"):
        inp.update(type="string", media_kind="video" if "video" in name.lower() else "audio")
        return inp
    if kind in ("string", "array") and (is_uri or PICTURE.search(name)) and not prop.get("enum") and \
            (kind == "string" or items.get("type", "string") == "string"):
        inp.update(type="array" if kind == "array" else "string", media_kind="image")
        if kind == "array":
            inp["is_list"] = True
            if isinstance(prop.get("maxItems"), int):
                inp["max"] = prop["maxItems"]
        return inp
    if prop.get("enum"):
        inp.update(type="enum", enum=[c for c in prop["enum"] if c is not None])
        return inp
    if kind == "array" and items.get("enum"):
        inp.update(type="enum", enum=items["enum"], is_list=True)
        return inp
    if kind in ("integer", "number"):
        inp["type"] = kind
        for src, dst in (("minimum", "min"), ("maximum", "max")):
            if isinstance(prop.get(src), (int, float)):
                inp[dst] = prop[src]
        return inp
    if kind == "boolean":
        inp["type"] = "boolean"
        return inp
    if kind in ("object", "array"):
        inp["type"] = "json"
        return inp
    inp["type"] = "string"
    if name in ("prompt", "negative_prompt") or prop.get("x-multiline"):
        inp["multiline"] = True
    return inp


def rename(inputs: list) -> list:
    """Give the well-known fields their normalized names, once each, keeping the old name in "wire"."""
    taken = {i["name"] for i in inputs}
    out = []
    for inp in inputs:
        name, new, invert = inp["name"], None, False
        if inp.get("media_kind") == "image":
            table = MASKS if name in MASKS else (LIST_PICTURE if inp.get("is_list") else SINGLE_PICTURE)
            new = table.get(name)
        elif name in RENAMES:
            new = RENAMES[name]
        elif name in INVERTED and inp.get("type") == "boolean":
            new, invert = INVERTED[name], True
        if new and new != name and new not in taken:
            inp = {**inp, "name": new, "wire": name}
            if invert:
                inp["wire_format"] = "invert"
                if isinstance(inp.get("default"), bool):
                    inp["default"] = not inp["default"]
            taken.add(new)
        out.append(inp)
    return out


VIDEO_CATEGORIES = ("text-to-video", "image-to-video")


def is_video_category(category: str) -> bool:
    return category in VIDEO_CATEGORIES


def tabs_for(category: str, inputs: list) -> list:
    """Where a model works: a required picture means img2img only; a text-to-image (or text-to-video) model with an
    optional picture field works in both tabs (the img2img picture goes there)."""
    pictures = [i for i in inputs if i.get("media_kind") == "image" and i["name"] not in ("mask_url",)]
    if category in ("image-to-image", "image-to-video") or any(i.get("required") for i in pictures):
        return ["img2img"]
    if any(i["name"] in MAIN_PICTURES for i in pictures):
        return ["txt2img", "img2img"]
    return ["txt2img"]
