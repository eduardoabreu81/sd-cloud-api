"""Write data/openrouter_catalog.json from OpenRouter's public image model list and endpoint prices (no key needed).
Run from the repository root: python tools/build_openrouter_catalog.py
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lib_cloud_api.providers.openrouter import fetch  # noqa: E402

if __name__ == "__main__":
    doc = fetch(None)
    path = os.path.join(ROOT, "data", "openrouter_catalog.json")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(doc, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    priced = sum(1 for m in doc["models"] if "price" in m)
    print(f"{path}: {doc['model_count']} models, {priced} with a price estimate")
