import json

import pytest

from lib_cloud_api import catalog as catalog_module
from lib_cloud_api.catalog import load_catalog, save_downloaded
from lib_cloud_api.costs import run_estimate
from lib_cloud_api.describe import describe
from lib_cloud_api.layout import layout_format
from lib_cloud_api.mapping import ForgeInputs, map_native, nearest_size, plan_slots, usable_in
from lib_cloud_api.pricing import estimate, resolution_px

BUNDLED = ["fal", "openrouter", "google", "openai"]


@pytest.mark.parametrize("provider", BUNDLED)
def test_every_bundled_model_maps_and_describes(provider):
    cat = load_catalog(provider)
    assert cat.source == "bundled" and cat.models
    usable = 0
    for model in cat.models:
        for tab in ("txt2img", "img2img"):
            if not usable_in(model, tab):
                continue
            usable += 1
            mapping = map_native(model, ForgeInputs(tab=tab, init_images=1, extra_images=1, has_mask=True))
            assert not mapping.missing, model["endpoint_id"]
            describe(model, tab)
            plan_slots(model, tab)
            cat.price(model["endpoint_id"])
    assert usable


def test_google_and_openai_models_work_in_both_tabs():
    for provider in ("google", "openai"):
        for model in load_catalog(provider).models:
            assert usable_in(model, "txt2img") and usable_in(model, "img2img"), model["endpoint_id"]


def test_remote_catalogs_start_empty_and_downloads_win(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog_module, "CACHE_DIR", str(tmp_path))
    assert load_catalog("wavespeed").models == [] and load_catalog("wavespeed").source == ""
    doc = {"provider": "wavespeed", "models": [{"endpoint_id": "a/b", "title": "B", "category": "text-to-image",
                                                "tabs": ["txt2img"], "inputs": [{"name": "prompt"}]}]}
    cat = save_downloaded("wavespeed", doc)
    assert cat.source == "downloaded" and cat.get("a/b")["title"] == "B"
    save_downloaded("openrouter", {"built_at": "2099-01-01T00:00:00Z", "models": []})
    assert load_catalog("openrouter").source == "downloaded"
    save_downloaded("openrouter", {"built_at": "2000-01-01T00:00:00Z", "models": []})
    assert load_catalog("openrouter").source == "bundled"  # an older download does not hide a newer shipped list
    assert json.loads((tmp_path / "wavespeed_catalog.json").read_text(encoding="utf-8"))["models"]


def test_prices_by_resolution_and_variant():
    assert resolution_px("512") == 512 and resolution_px("8K") == 8192 and resolution_px("2.5K") == 2560
    google = load_catalog("google")
    nb2 = google.price("gemini-3.1-flash-image")
    assert estimate(nb2, width=512, height=512, images=1, args={"resolution": "512"}) == 0.045
    assert estimate(nb2, width=1024, height=1024, images=2, args={"resolution": "2K"}) == pytest.approx(0.202)
    tags = {"kind": "by_tags", "usd": [[["low", "1k"], 0.01], [["high", "1k"], 0.02], [["high", "2k"], 0.05], [[], 0.03]]}
    assert estimate(tags, width=1024, height=1024, images=1, args={"quality": "low", "resolution": "1K"}) == 0.01
    assert estimate(tags, width=2048, height=2048, images=1, args={"quality": "high", "resolution": "2K"}) == 0.05
    # quality left to the model: the base line is the only one that fully matches
    assert estimate(tags, width=1024, height=1024, images=1, args={"resolution": "1K"}) == 0.03
    no_base = {"kind": "by_tags", "usd": tags["usd"][:3]}
    assert estimate(no_base, width=1024, height=1024, images=1, args={"resolution": "1K"}) == 0.02


def test_estimate_message_names_the_provider_note():
    model = load_catalog("openai").get("gpt-image-2.6-flare")
    r = run_estimate(model, None, tab="txt2img", width=1024, height=1024, batch_size=2, batch_count=1,
                     price_note="OpenAI bills by tokens.")
    assert r["confirm"] and r["usd"] is None and "OpenAI bills by tokens." in r["message"]


def test_describe_uses_structured_prices():
    model = load_catalog("google").get("gemini-nano-banana-3")
    info = describe(model, "txt2img")["info"]
    assert "$0.0336 at 1K" in info and "no estimate" not in info
    info = describe(load_catalog("openai").get("gpt-image-2"), "txt2img")["info"]
    assert "tokens" in info


def test_nearest_size_and_layout_format():
    assert nearest_size(["1024x1024", "1536x1024", "1024x1536"], 1344, 768) == "1536x1024"
    assert nearest_size(["1024*1024", "2048*2048"], 2000, 2000) == "2048*2048"
    assert layout_format({"inputs": [{"name": "bounding_boxes"}]}) == "coords"
    assert layout_format({"inputs": [{"name": "vgl"}]}) == "moss"
    assert layout_format({"inputs": [{"name": "structured_prompt"}]}) == "ideogram"
    assert layout_format(None) == ""
