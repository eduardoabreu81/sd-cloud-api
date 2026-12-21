import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _empty_catalog_cache(tmp_path_factory, monkeypatch):
    """Tests see only the catalogs bundled in data/, never a list the 🔄 button downloaded into cache/."""
    from lib_cloud_api import catalog

    monkeypatch.setattr(catalog, "CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
    monkeypatch.setattr(catalog, "_cache", {})
