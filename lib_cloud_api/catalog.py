"""Model catalogs, one per provider: shipped in data/, or downloaded with the person's key into cache/.

Of a downloaded list (🔄 in the accordion) and the shipped one, the one built last wins: an update of the extension
that ships a newer list (with video models, say) is not hidden by an older download. WaveSpeed and Replicate ship
none: their lists need the key, so until it is set and 🔄 pressed they have no models.
"""

from __future__ import annotations

import json
import os
import threading

from .mapping import usable_in
from .pricing import parse_pricing, parse_video_pricing

KINDS = ("image", "video")


def output_kind(model: dict) -> str:
    return "video" if model.get("output") == "video" else "image"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
CACHE_DIR = os.path.join(ROOT, "cache")


class Catalog:
    def __init__(self, doc: dict, provider: str | None = None, source: str = ""):
        self.provider = provider or doc.get("provider", "fal")
        self.built_at = doc.get("built_at", "")
        self.source = source            # "bundled", "downloaded" or "" (no list yet)
        self.models = [m for m in doc.get("models", []) if m.get("endpoint_id")]
        self.by_id = {m["endpoint_id"]: m for m in self.models}
        self._prices = {}

    def get(self, endpoint_id: str) -> dict | None:
        return self.by_id.get(endpoint_id)

    def price(self, endpoint_id: str) -> dict | None:
        if endpoint_id not in self._prices:
            model = self.by_id.get(endpoint_id) or {}
            if "price" in model:
                self._prices[endpoint_id] = model["price"]
            elif output_kind(model) == "video":
                self._prices[endpoint_id] = parse_video_pricing(model.get("pricing"))
            else:
                self._prices[endpoint_id] = parse_pricing(model.get("pricing"))
        return self._prices[endpoint_id]

    def models_for(self, tab: str, favorites=(), kind: str = "image") -> list[dict]:
        """Models of one kind (image or video) usable in a tab: favorites first, then featured ones, then by title;
        deprecated ones last."""
        favorites = set(favorites)
        models = [m for m in self.models if output_kind(m) == kind and usable_in(m, tab)]
        return sorted(models, key=lambda m: (m["endpoint_id"] not in favorites, bool(m.get("deprecated")),
                                             not m.get("featured"),
                                             m.get("title", "").lower(), m["endpoint_id"]))

    @staticmethod
    def label(model: dict, favorite: bool = False) -> str:
        """Dropdown text. The endpoint id goes last, so two models with one title stay apart."""
        star = "★ " if favorite else ""
        lab = f" · {model['lab']}" if model.get("lab") else ""
        return f"{star}{model.get('title', model['endpoint_id'])}{lab} · {model['endpoint_id']}"


_cache: dict = {}
_lock = threading.Lock()


def _paths(provider: str) -> list[tuple[str, str]]:
    name = f"{provider}_catalog.json"
    return [(os.path.join(CACHE_DIR, name), "downloaded"), (os.path.join(DATA_DIR, name), "bundled")]


def load_catalog(provider: str = "fal", path: str | None = None) -> Catalog:
    if path:
        with open(path, encoding="utf-8") as handle:
            return Catalog(json.load(handle), provider, "bundled")
    with _lock:
        present = [(path, source, os.path.getmtime(path)) for path, source in _paths(provider) if os.path.isfile(path)]
        stamps = tuple((path, stamp) for path, _source, stamp in present)
        cached = _cache.get(provider)
        if cached and cached[0] == stamps:
            return cached[1]
        best = None
        for path, source, _stamp in present:
            try:
                with open(path, encoding="utf-8") as handle:
                    catalog = Catalog(json.load(handle), provider, source)
            except (OSError, ValueError):
                continue
            if best is None or catalog.built_at > best.built_at:  # ISO times compare as text; ties keep the download
                best = catalog
        best = best or Catalog({"models": []}, provider, "")
        _cache[provider] = (stamps, best)
        return best


def save_downloaded(provider: str, doc: dict) -> Catalog:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{provider}_catalog.json")
    temp = path + ".part"
    with open(temp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(doc, handle, ensure_ascii=False)
    os.replace(temp, path)
    with _lock:
        _cache.pop(provider, None)
    return load_catalog(provider)
