import pytest

from lib_cloud_api.costs import run_estimate
from lib_cloud_api.infotext import build, quote
from lib_cloud_api.mapping import DEFAULT_CHOICE, plan_slots
from lib_cloud_api.pricing import parse_pricing
from lib_cloud_api.slots_ui import ORDER, POOL, collect, pool_size, updates

NANO = {
    "endpoint_id": "fal-ai/nano-banana-2", "title": "Nano Banana 2", "category": "text-to-image",
    "inputs": [
        {"name": "prompt", "type": "string", "required": True},
        {"name": "thinking_level", "type": "enum", "enum": ["minimal", "high"], "description": "How much to think."},
        {"name": "temperature", "type": "number", "min": 0, "max": 2},
        {"name": "num_images", "type": "integer", "default": 1, "min": 1, "max": 4},
        {"name": "resolution", "type": "enum", "default": "1K", "enum": ["0.5K", "1K", "2K", "4K"]},
        {"name": "enable_web_search", "type": "boolean", "default": False},
        {"name": "garment_image_url", "type": "string", "media_kind": "image", "required": True},
    ],
}
NANO_PRICE = parse_pricing("Your request will cost $0.08 per image. 2K and 4K outputs will be charged at 1.5 times "
                           "and 2 times the standard rate, respectively.")


def test_updates_cover_the_whole_pool_in_order():
    ups = updates(plan_slots(NANO, "txt2img"))
    assert len(ups) == pool_size() == sum(POOL.values())
    dropdown = ups[0]
    assert dropdown["visible"] and dropdown["choices"] == [DEFAULT_CHOICE, "minimal", "high"]
    assert dropdown["value"] == DEFAULT_CHOICE and dropdown["info"] == "How much to think."
    assert ups[1] == {"visible": False, "value": None, "choices": []}
    toggle = ups[POOL["dropdown"]]
    assert toggle["visible"] and toggle["value"] is False
    number = ups[POOL["dropdown"] + POOL["toggle"]]
    assert number["minimum"] == 0 and number["maximum"] == 2 and number["value"] is None and "(0 to 2)" in number["info"]
    picture_start = sum(POOL[k] for k in ORDER[:-1])
    assert ups[picture_start]["visible"] and ups[picture_start]["label"] == "Garment image url (required)"


def test_collect_maps_values_back_to_fields():
    plan = plan_slots(NANO, "txt2img")
    values = [None] * pool_size()
    values[0] = "high"
    values[POOL["dropdown"]] = True
    values[POOL["dropdown"] + POOL["toggle"]] = 0.7
    picture_start = sum(POOL[k] for k in ORDER[:-1])
    values[picture_start] = "PIL"
    plain, pictures = collect(plan, values)
    assert plain == {"thinking_level": "high", "enable_web_search": True, "temperature": 0.7}
    assert pictures == {"garment_image_url": "PIL"}
    with pytest.raises(ValueError):
        collect(plan, [None])


def test_collect_drops_dropdown_values_the_model_does_not_offer():
    """An HTTP API call that sends only the first three arguments gets, in the slots, the values of the model that
    was on screen when the interface was built (here a video model's duration)."""
    plan = plan_slots(NANO, "txt2img")
    values = [None] * pool_size()
    values[0] = "5"
    plain, _ = collect(plan, values)
    assert "thinking_level" not in plain


def test_run_estimate_multiplies_batch_count_and_asks_over_the_limit():
    r = run_estimate(NANO, NANO_PRICE, tab="txt2img", width=1344, height=768, batch_size=2, batch_count=2, limit=0.25)
    assert r["images"] == 4 and r["usd"] == pytest.approx(0.12 * 4) and r["confirm"]
    assert "above your $0.25 limit" in r["message"]
    small = run_estimate(NANO, NANO_PRICE, tab="txt2img", width=1024, height=1024, batch_size=1, batch_count=1)
    assert small["usd"] == pytest.approx(0.08) and not small["confirm"]


def test_run_estimate_without_a_price_asks_only_for_batches():
    model = {"title": "Mystery", "category": "text-to-image", "inputs": [{"name": "prompt", "type": "string"}]}
    assert not run_estimate(model, None, tab="txt2img", width=1024, height=1024, batch_size=1, batch_count=1)["confirm"]
    r = run_estimate(model, None, tab="txt2img", width=1024, height=1024, batch_size=1, batch_count=3)
    assert r["confirm"] and r["usd"] is None and "no price" in r["message"]


def test_infotext_round_trips_through_quoting():
    text = build(prompt="a fox, red", negative_prompt="blurry", width=1344, height=768, seed=42, provider="fal",
                 endpoint="fal-ai/flux-2-max", title="Flux 2 Max", options={"safety_tolerance": "3"},
                 request={"prompt": "a fox", "image_size": {"width": 1344, "height": 768}, "image_url": "data:image/png;base64,AAA"})
    first, neg, params = text.split("\n")
    assert first == "a fox, red" and neg == "Negative prompt: blurry"
    assert "Cloud model: fal-ai/flux-2-max" in params
    assert 'Cloud options: "{\\"safety_tolerance\\":\\"3\\"}"' in params
    assert "image_url" not in params and "Seed: 42" in params
    assert quote("plain") == "plain"


def test_describe_lists_uses_ignored_and_notes():
    from lib_cloud_api.describe import describe

    d = describe(NANO, "txt2img")
    assert d["ignored"] == ["steps", "cfg", "neg"]
    assert "**Width × Height** → resolution (smallest that fits)" in d["mapping"]
    assert "**Batch size** → num_images (up to 4 per request)" in d["mapping"]
    assert "Ignored: Sampling method, Schedule type, Sampling steps, CFG Scale, Negative prompt" in d["mapping"]
    assert d["info"].endswith("`fal-ai/nano-banana-2`") and d["json_label"] == "Advanced JSON"
    edit = dict(NANO, category="image-to-image", inputs=NANO["inputs"] + [
        {"name": "image_urls", "type": "string", "media_kind": "image", "is_list": True}])
    e = describe(edit, "img2img")
    assert "denoise" in e["ignored"]
    assert "**img2img picture + ImageStitch gallery** → image_urls" in e["mapping"]
