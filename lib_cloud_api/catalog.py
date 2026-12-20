"""The model catalog shipped in data/: loading, lookup and the per-tab model lists."""

from __future__ import annotations

import json
import os
from functools import lru_cache

from .mapping import usable_in
from .pricing import parse_pricing

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


class Catalog:
    def __init__(self, doc: dict):
        self.provider = doc.get("provider", "fal")
        self.built_at = doc.get("built_at", "")
        self.models = [m for m in doc.get("models", []) if m.get("endpoint_id")]
        self.by_id = {m["endpoint_id"]: m for m in self.models}
        self._prices = {}

    def get(self, endpoint_id: str) -> dict | None:
        return self.by_id.get(endpoint_id)

    def price(self, endpoint_id: str) -> dict | None:
        if endpoint_id not in self._prices:
            model = self.by_id.get(endpoint_id) or {}
            self._prices[endpoint_id] = parse_pricing(model.get("pricing"))
        return self._prices[endpoint_id]

    def models_for(self, tab: str, favorites=()) -> list[dict]:
        """Models usable in a tab: favorites first, then fal's featured ones, then by title."""
        favorites = set(favorites)
        models = [m for m in self.models if usable_in(m, tab)]
        return sorted(models, key=lambda m: (m["endpoint_id"] not in favorites, not m.get("featured"),
                                             m.get("title", "").lower(), m["endpoint_id"]))

    @staticmethod
    def label(model: dict, favorite: bool = False) -> str:
        """Dropdown text. The endpoint id goes last, so two models with one title stay apart."""
        star = "★ " if favorite else ""
        lab = f" · {model['lab']}" if model.get("lab") else ""
        return f"{star}{model.get('title', model['endpoint_id'])}{lab} · {model['endpoint_id']}"


@lru_cache(maxsize=4)
def load_catalog(path: str | None = None) -> Catalog:
    path = path or os.path.join(DATA_DIR, "fal_catalog.json")
    with open(path, encoding="utf-8") as handle:
        return Catalog(json.load(handle))
