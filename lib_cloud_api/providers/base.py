"""What every provider shares: the run result, the translation from normalized fields back to the provider's own
names, and the Provider record the registry holds.

Normalized models: every catalog, whatever its source, is turned into the shape of data/fal_catalog.json, with the
field names lib_cloud_api/mapping.py understands (prompt, image_size, image_urls, mask_url, num_images...). An input
renamed on the way keeps its own name in "wire", and "wire_format" says how to write the value back:
  "star"   {"width": w, "height": h} -> "w*h"   (WaveSpeed sizes)
  "x"      {"width": w, "height": h} -> "wxh"   (OpenAI, OpenRouter)
  "invert" True <-> False                       (disable_safety_checker -> enable_safety_checker)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from ..errors import CloudError


@dataclass
class Result:
    images: list = field(default_factory=list)   # picture bytes, in output order
    seed: int | None = None                       # the seed the provider reports, when it reports one
    note: str = ""                                # a line for the console (cost, revised prompt...)
    videos: list = field(default_factory=list)   # video bytes (MP4), for video models


def is_video(model: dict) -> bool:
    return model.get("output") == "video"


StatusFn = Callable[[str, "int | None"], None]   # phase ("queued", "running", "downloading"), queue position
StopFn = Callable[[], bool]


def size_text(value, form: str) -> object:
    if not isinstance(value, dict):
        return value
    sep = "*" if form == "star" else "x"
    return f"{int(value['width'])}{sep}{int(value['height'])}"


def wire_args(model: dict, args: dict) -> dict:
    """Normalized arguments -> the provider's own field names and value forms. Keys the model does not list (from
    Advanced JSON) go out as they are."""
    by = {i["name"]: i for i in model.get("inputs", [])}
    out = {}
    for name, value in args.items():
        inp = by.get(name, {})
        form = inp.get("wire_format")
        if form in ("star", "x"):
            value = size_text(value, form)
        elif form == "invert" and isinstance(value, bool):
            value = not value
        out[inp.get("wire", name)] = value
    return out


def media_fields(model: dict) -> dict:
    """name -> input, for the picture fields."""
    return {i["name"]: i for i in model.get("inputs", []) if i.get("media_kind") == "image"}


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    key_setting: str               # option key in Settings
    env: tuple                     # environment variables that also hold the key
    catalog: str                   # "bundled": shipped in data/; "remote": downloaded with the key into cache/
    refresh: bool                  # whether 🔄 can download a fresh model list
    key_for_catalog: bool          # whether downloading the list needs the key
    site: str                      # where the person checks prices and keys
    make_client: Callable          # (key, timeout) -> client with run(model, args, on_status=, should_stop=)
    fetch: Callable | None = None  # (key, session) -> catalog doc
    price_note: str = ""           # said when a model has no readable price
    fallback_options: tuple = ()   # other extensions' settings that may hold the same key (Civitai Browser's)
    currency: str = "usd"          # "usd", or "buzz" for Civitai (priced live by the provider, not from the list)
    video: bool = False            # whether the provider has video models (the Image / Video switch lists it)

    def client(self, key: str, timeout: float):
        if not key:
            from ..http import need_key

            raise need_key(self.label, f"{self.label} API key", self.env)
        return self.make_client(key, timeout)


def require_images(images: list, title: str) -> list:
    if not images:
        raise CloudError(f"{title} answered without a picture.")
    return images


def result_from(model: dict, files: list, title: str, **extra) -> Result:
    """Downloaded outputs as a Result: videos for a video model, pictures otherwise."""
    if is_video(model):
        if not files:
            raise CloudError(f"{title} answered without a video.")
        return Result(videos=files, **extra)
    return Result(images=require_images(files, title), **extra)
