"""Write data/google_catalog.json and data/openai_catalog.json: the providers that publish no machine-readable list
of image models with their fields. Every value below comes from the provider's docs, checked on 20-12-2026:
  Google: https://ai.google.dev/gemini-api/docs/image-generation, /models and /pricing
  OpenAI: https://developers.openai.com/api/docs/guides/image-generation, the images reference and /pricing
Run from the repository root: python tools/manual_catalogs.py
"""

from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKED = "2026-12-20"

PROMPT = {"name": "prompt", "type": "string", "required": True, "multiline": True}
SEED = {"name": "seed", "type": "integer", "description": "Same seed and prompt give similar pictures"}
BOTH = ["txt2img", "img2img"]

# ---- Google AI Studio ----

RATIOS = ["1:1", "1:4", "4:1", "1:8", "8:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"]
CLASSIC_RATIOS = ["1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"]


def google_model(model_id, title, *, resolutions, prices, ratios=RATIOS, note="", featured=False, deprecated=False):
    inputs = [PROMPT,
              {"name": "image_urls", "type": "array", "media_kind": "image", "is_list": True, "max": 14,
               "description": "Reference pictures, up to 14"},
              {"name": "aspect_ratio", "type": "enum", "enum": ratios}]
    if resolutions:
        inputs.append({"name": "resolution", "type": "enum", "enum": resolutions, "default": "1K"})
    inputs.append(SEED)
    if isinstance(prices, dict):
        price = {"kind": "image_by_res", "usd": prices}
        text = ", ".join(f"${usd} at {res}" for res, usd in prices.items())
    else:
        price = {"kind": "image", "usd": prices}
        text = f"${prices} per image"
    return {"endpoint_id": model_id, "title": title, "lab": "Google", "category": "text-to-image", "tabs": BOTH,
            "featured": featured, "deprecated": deprecated, "description": note, "pricing": f"{text} (Google's pricing page, {CHECKED})",
            "price": price, "inputs": inputs}


OMNI_RATES = [[["360p"], 0.02317], [["720p"], 0.0695], [["1080p"], 0.10426], [["4k"], 0.20851]]


def omni_model(model_id, title, *, featured=False, deprecated=False, note=""):
    """Gemini Omni Flash, the Gemini API's video model (Veo was shut down there on 22-10-2026). Billed by output
    video tokens at $12 per million: 1,931 tokens a second at 360p, 5,792 at 720p, 8,688 at 1080p, 17,376 at 4K."""
    inputs = [PROMPT,
              {"name": "image_url", "type": "string", "media_kind": "image",
               "description": "Starting picture (from img2img)"},
              {"name": "last_frame", "type": "string", "media_kind": "image",
               "description": "Last frame: with the img2img picture, the clip runs from one to the other (3 to 10 s)"},
              {"name": "aspect_ratio", "type": "enum", "enum": ["16:9", "9:16"], "default": "16:9"},
              {"name": "resolution", "type": "enum", "enum": ["360p", "720p", "1080p", "4k"], "default": "720p",
               "description": "1080p and 4K are upscaled"},
              {"name": "duration", "type": "enum", "enum": list(range(3, 16)), "default": 5,
               "description": "Length of the clip in seconds"}]
    text = ", ".join(f"${usd}/s at {tags[0]}" for tags, usd in OMNI_RATES)
    return {"endpoint_id": model_id, "title": title, "lab": "Google", "category": "text-to-video", "tabs": BOTH,
            "output": "video", "featured": featured, "deprecated": deprecated, "description": note,
            "pricing": f"{text}, native audio included (Google's pricing page, 2026-12-21)",
            "price": {"kind": "per_second", "rates": OMNI_RATES}, "inputs": inputs}


GOOGLE = [
    omni_model("gemini-omni-1.2-flash", "Gemini Omni 1.2 Flash", featured=True,
               note="Gemini API video model: 3 to 15 s with native audio, 16:9 or 9:16"),
    omni_model("gemini-omni-1.1-flash", "Gemini Omni 1.1 Flash (deprecated)", deprecated=True,
               note="Google routes it to Gemini Omni 1.2 Flash at that model's rates"),
    google_model("gemini-nano-banana-3", "Nano Banana 3", resolutions=["1K", "2K", "4K", "8K"],
                 prices={"1K": 0.0336, "2K": 0.0504, "4K": 0.113, "8K": 0.3402}, note="Newest Gemini image model",
                 featured=True),
    google_model("gemini-nano-banana-2.1", "Nano Banana 2.1", resolutions=["1K", "2K", "4K"],
                 prices={"1K": 0.0336, "2K": 0.0504, "4K": 0.113}),
    google_model("gemini-3.1-flash-image", "Nano Banana 2", resolutions=["512", "1K", "2K", "4K"],
                 prices={"0.5K": 0.045, "1K": 0.067, "2K": 0.101, "4K": 0.151}, featured=True),
    google_model("gemini-3.1-flash-lite-image", "Nano Banana 2 Lite", resolutions=None, prices=0.0336),
    google_model("gemini-3-pro-image", "Nano Banana Pro", resolutions=["1K", "2K", "4K"],
                 prices={"1K": 0.134, "2K": 0.134, "4K": 0.24}),
    google_model("gemini-2.5-flash-image", "Nano Banana (legacy)", resolutions=None, prices=0.039,
                 ratios=CLASSIC_RATIOS, note="Google shuts it down on 15 March 2027; Nano Banana 2 Lite replaces it",
                 deprecated=True),
]

# ---- OpenAI ----

OPENAI_PRICE = (f"Billed by tokens: $30 per million output image tokens, $8 per million input image tokens "
                f"(OpenAI's pricing page, {CHECKED}). OpenAI publishes no per-image price.")


def openai_model(model_id, title, *, custom_size=True, top_quality=True, complexity=False, note="", featured=False,
                 deprecated=False):
    qualities = ["auto", "low", "medium", "high"] + (["xhigh", "max"] if top_quality else [])
    size = ({"name": "image_size", "type": "object", "has_custom_size": True, "wire": "size", "wire_format": "x",
             "snap": "openai"} if custom_size else
            {"name": "image_size", "type": "enum", "enum": ["1024x1024", "1536x1024", "1024x1536"], "wire": "size"})
    inputs = [PROMPT, size,
              {"name": "image_urls", "type": "array", "media_kind": "image", "is_list": True, "max": 16,
               "wire": "images", "description": "Pictures to edit or use as reference, up to 16"},
              {"name": "mask_url", "type": "string", "media_kind": "image", "wire": "mask",
               "description": "Where to edit the first picture"},
              {"name": "num_images", "type": "integer", "min": 1, "max": 10, "default": 1, "wire": "n"},
              {"name": "quality", "type": "enum", "enum": qualities, "default": "auto"},
              {"name": "background", "type": "enum", "enum": ["auto", "transparent", "opaque"], "default": "auto",
               "description": "Transparent needs PNG or WebP"}]
    if complexity:
        inputs.append({"name": "complexity", "type": "enum", "enum": ["low", "medium", "high"],
                       "description": "Omitted means high"})
    inputs += [{"name": "moderation", "type": "enum", "enum": ["auto", "low"], "default": "auto"},
               {"name": "output_format", "type": "enum", "enum": ["png", "webp", "jpeg"], "default": "png"},
               {"name": "output_compression", "type": "integer", "min": 0, "max": 100, "default": 100}]
    return {"endpoint_id": model_id, "title": title, "lab": "OpenAI", "category": "text-to-image", "tabs": BOTH,
            "featured": featured, "deprecated": deprecated, "description": note, "pricing": OPENAI_PRICE, "inputs": inputs}


OPENAI = [
    openai_model("gpt-image-2.6-sunburst", "GPT Image 2.6 Sunburst", complexity=True, featured=True),
    openai_model("gpt-image-2.6-flare", "GPT Image 2.6 Flare", complexity=True, featured=True),
    openai_model("gpt-image-2.5-sunburst", "GPT Image 2.5 Sunburst"),
    openai_model("gpt-image-2.5-flare", "GPT Image 2.5 Flare"),
    openai_model("gpt-image-2", "GPT Image 2 (deprecated)", custom_size=False, top_quality=False,
                 note="OpenAI shuts it down on 10 February 2027", deprecated=True),
]


def write(provider: str, models: list, source: str) -> None:
    doc = {"version": 1, "provider": provider, "built_at": f"{CHECKED}T00:00:00Z", "source": source,
           "model_count": len(models), "models": models}
    path = os.path.join(ROOT, "data", f"{provider}_catalog.json")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(doc, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    print(f"{path}: {len(models)} models")


if __name__ == "__main__":
    write("google", GOOGLE, "Written by hand from https://ai.google.dev/gemini-api/docs/image-generation")
    write("openai", OPENAI, "Written by hand from https://developers.openai.com/api/docs/guides/image-generation")
    import sys

    sys.path.insert(0, ROOT)
    from lib_cloud_api.providers import novelai

    write("novelai", novelai.catalog_models(), "Written by hand from https://image.novelai.net/docs and Metachs' "
          "sdwebui-nai-api")
