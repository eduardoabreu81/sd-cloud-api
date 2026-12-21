import pytest

from lib_cloud_api.catalog import load_catalog
from lib_cloud_api.mapping import (
    DEFAULT_CHOICE,
    ForgeInputs,
    map_native,
    nearest_preset,
    nearest_ratio,
    parse_json_override,
    plan_slots,
    resolution_choice,
    slot_args,
    usable_in,
)

FLUX_DEV = {
    "endpoint_id": "fal-ai/flux/dev", "category": "text-to-image",
    "inputs": [
        {"name": "prompt", "type": "string", "required": True},
        {"name": "image_size", "type": "enum", "default": "landscape_4_3", "has_custom_size": True,
         "enum": ["square_hd", "square", "portrait_4_3", "portrait_16_9", "landscape_4_3", "landscape_16_9",
                  "custom_size"]},
        {"name": "num_inference_steps", "type": "integer", "default": 28, "min": 1, "max": 50},
        {"name": "seed", "type": "integer"},
        {"name": "guidance_scale", "type": "number", "default": 3.5, "min": 1, "max": 20},
        {"name": "num_images", "type": "integer", "default": 1, "min": 1, "max": 4},
        {"name": "enable_safety_checker", "type": "boolean", "default": True},
        {"name": "output_format", "type": "enum", "default": "jpeg", "enum": ["jpeg", "png"]},
        {"name": "acceleration", "type": "enum", "default": "none", "enum": ["none", "regular", "high"]},
    ],
}

NANO_EDIT = {
    "endpoint_id": "fal-ai/nano-banana-2/edit", "category": "image-to-image",
    "inputs": [
        {"name": "prompt", "type": "string", "required": True},
        {"name": "image_urls", "type": "string", "media_kind": "image", "is_list": True},
        {"name": "history", "type": "json"},
        {"name": "thinking_level", "type": "enum", "enum": ["minimal", "high"]},
        {"name": "temperature", "type": "number", "min": 0, "max": 2},
        {"name": "max_output_tokens", "type": "integer", "min": 1, "max": 32768},
        {"name": "num_images", "type": "integer", "default": 1, "min": 1, "max": 4},
        {"name": "aspect_ratio", "type": "enum", "default": "auto",
         "enum": ["auto", "21:9", "16:9", "3:2", "4:3", "1:1", "3:4", "2:3", "9:16"]},
        {"name": "resolution", "type": "enum", "default": "1K", "enum": ["0.5K", "1K", "2K", "4K"]},
        {"name": "video_url", "type": "string", "media_kind": "video"},
        {"name": "enable_web_search", "type": "boolean", "default": False},
    ],
}


def test_size_helpers():
    assert nearest_preset(["square_hd", "square", "landscape_16_9", "portrait_4_3"], 1344 / 768) == "landscape_16_9"
    assert nearest_preset(["square", "square_hd"], 1.0) == "square_hd"
    assert nearest_ratio(["21:9", "16:9", "3:2", "1:1"], 1344 / 768) == "16:9"
    assert nearest_ratio(["auto"], 1.0) is None
    assert resolution_choice(["1K", "2K", "4K"], 1344) == "2K"
    assert resolution_choice(["1K", "2K"], 5000) == "2K"
    assert resolution_choice(["1MP", "4MP"], 1024) == "1MP"


def test_txt2img_flux_dev_uses_everything_forge_has():
    m = map_native(FLUX_DEV, ForgeInputs(prompt="a cat", width=1344, height=768, seed=7, batch_size=2, steps=60,
                                         cfg_scale=4.0))
    assert m.args == {"prompt": "a cat", "seed": 7, "image_size": {"width": 1344, "height": 768},
                      "num_images": 2, "num_inference_steps": 50, "guidance_scale": 4.0}
    assert m.per_call == 2 and m.calls == 1
    assert m.ignored == ["Sampling method", "Schedule type", "Negative prompt"]
    assert not m.missing


def test_batch_beyond_num_images_max_splits_into_calls():
    m = map_native(FLUX_DEV, ForgeInputs(batch_size=6))
    assert (m.per_call, m.calls, m.args["num_images"]) == (4, 2, 4)


def test_no_num_images_means_one_call_per_image():
    model = {"category": "text-to-image", "inputs": [{"name": "prompt", "type": "string", "required": True}]}
    m = map_native(model, ForgeInputs(batch_size=3))
    assert (m.per_call, m.calls) == (1, 3)
    assert "num_images" not in m.args


def test_img2img_edit_maps_pictures_ratio_and_resolution():
    m = map_native(NANO_EDIT, ForgeInputs(tab="img2img", width=1344, height=768, init_images=1, extra_images=1))
    assert m.media == {"image_urls": ["init", "extra"]}
    assert m.args["aspect_ratio"] == "16:9" and m.args["resolution"] == "2K"
    assert "Denoising strength" in m.ignored and "CFG Scale" in m.ignored


def test_image_url_with_references_and_mask():
    model = {"category": "image-to-image", "inputs": [
        {"name": "prompt", "type": "string", "required": True},
        {"name": "image_url", "type": "string", "media_kind": "image", "required": True},
        {"name": "reference_image_urls", "type": "string", "media_kind": "image", "is_list": True},
        {"name": "mask_url", "type": "string", "media_kind": "image"},
        {"name": "strength", "type": "number", "default": 0.8, "min": 0, "max": 1},
    ]}
    m = map_native(model, ForgeInputs(tab="img2img", init_images=1, extra_images=2, has_mask=True,
                                      denoising_strength=1.5))
    assert m.media == {"image_url": ["init"], "reference_image_urls": ["extra"], "mask_url": ["mask"]}
    assert m.args["strength"] == 1


def img(name, required=False, is_list=False, kind="image"):
    return {"name": name, "type": "string", "media_kind": kind, "required": required, "is_list": is_list}


PROMPT = {"name": "prompt", "type": "string", "required": True}


def test_try_on_uses_the_img2img_picture_as_the_person_and_a_slot_for_the_garment():
    model = {"category": "image-to-image", "inputs": [PROMPT, img("person_image_url", True), img("garment_image_urls", True, True)]}
    assert usable_in(model, "img2img")
    m = map_native(model, ForgeInputs(tab="img2img", init_images=1))
    assert m.media == {"person_image_url": ["init"]} and not m.missing
    slots = plan_slots(model, "img2img").slots
    assert [(s.name, s.widget, s.required, s.is_list) for s in slots] == [("garment_image_urls", "image", True, True)]


def test_required_image_url_comes_first_and_the_gallery_fills_the_list():
    # Ideogram V3 Edit: image_url (required) with an optional image_urls list and a mask
    model = {"category": "image-to-image", "inputs": [PROMPT, img("image_urls", is_list=True), img("image_url", True), img("mask_url", True)]}
    m = map_native(model, ForgeInputs(tab="img2img", init_images=1, extra_images=2, has_mask=True))
    assert m.media == {"image_url": ["init"], "image_urls": ["extra"], "mask_url": ["mask"]}


def test_required_references_come_from_the_gallery():
    # Ideogram V3 Character: image_urls plus required reference_image_urls
    model = {"category": "image-to-image", "inputs": [PROMPT, img("image_urls", is_list=True), img("reference_image_urls", True, True)]}
    m = map_native(model, ForgeInputs(tab="img2img", init_images=1, extra_images=1))
    assert m.media == {"image_urls": ["init"], "reference_image_urls": ["extra"]}
    assert map_native(model, ForgeInputs(tab="img2img", init_images=1)).missing == ["reference_image_urls"]


def test_single_reference_takes_the_img2img_picture():
    model = {"category": "image-to-image", "inputs": [PROMPT, img("reference_image_url", True)]}  # PuLID
    assert map_native(model, ForgeInputs(tab="img2img", init_images=1, extra_images=3)).media == {"reference_image_url": ["init"]}


def test_txt2img_references_come_from_the_gallery():
    model = {"category": "text-to-image", "inputs": [PROMPT, img("reference_image_urls", True, True)]}  # Krea 2 Style
    assert usable_in(model, "txt2img") and not usable_in(model, "img2img")
    assert map_native(model, ForgeInputs(extra_images=2)).media == {"reference_image_urls": ["extra"]}


def test_text_to_image_models_that_need_a_picture_move_to_img2img():
    model = {"category": "text-to-image", "inputs": [PROMPT, img("image_url", True), img("mask_url", True)]}  # inpainting
    assert not usable_in(model, "txt2img") and usable_in(model, "img2img")


def test_models_that_need_a_video_stay_out():
    model = {"category": "image-to-image", "inputs": [PROMPT, img("video_url", True, kind="video")]}
    assert not usable_in(model, "img2img") and not usable_in(model, "txt2img")


def test_picture_slots_stop_at_three():
    model = {"category": "image-to-image", "inputs": [PROMPT, img("image_url", True)] + [img(f"extra_{i}") for i in range(5)]}
    plan = plan_slots(model, "img2img")
    assert [s.name for s in plan.slots] == ["extra_0", "extra_1", "extra_2"]
    assert plan.unsupported_media == ["extra_3", "extra_4"]


def test_slot_plan_sorts_fields_into_layers():
    plan = plan_slots(NANO_EDIT)
    names = {s.name: s for s in plan.slots}
    assert set(names) == {"thinking_level", "temperature", "max_output_tokens", "enable_web_search"}
    assert names["thinking_level"].choices == [DEFAULT_CHOICE, "minimal", "high"]
    assert names["temperature"].widget == "number"           # no default: free number, never a slider
    assert names["max_output_tokens"].widget == "number"     # range too wide for a slider
    assert names["enable_web_search"].widget == "checkbox"
    assert plan.json_fields == ["history"]
    assert plan.unsupported_media == ["video_url"]
    assert not [x for x in plan.slots if x.kind == "picture"]

    flux = plan_slots(FLUX_DEV)
    assert [s.name for s in flux.slots] == ["acceleration"]
    assert flux.settings_fields == ["enable_safety_checker", "output_format"]


def test_slot_overflow_goes_to_json():
    model = {"inputs": [{"name": f"flag_{i}", "type": "boolean"} for i in range(8)]}
    plan = plan_slots(model)
    assert len(plan.slots) == 6 and plan.json_fields == ["flag_6", "flag_7"]


def test_slider_ranges_are_numbers_with_min_below_max():
    for model in load_catalog().models:
        for slot in plan_slots(model).slots:
            if slot.widget == "slider":
                assert isinstance(slot.minimum, float) and isinstance(slot.maximum, float)
                assert slot.minimum < slot.maximum, (model["endpoint_id"], slot.name)


def test_slot_args_send_only_changes():
    plan = plan_slots(NANO_EDIT)
    values = {"thinking_level": DEFAULT_CHOICE, "temperature": 0.7, "max_output_tokens": None,
              "enable_web_search": False}
    assert slot_args(plan, values) == {"temperature": 0.7}
    assert slot_args(plan, {"thinking_level": "high", "enable_web_search": True}) == {
        "thinking_level": "high", "enable_web_search": True}


def test_json_override():
    assert parse_json_override("") == {}
    assert parse_json_override('{"loras": [{"path": "x", "scale": 1}]}') == {"loras": [{"path": "x", "scale": 1}]}
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_json_override("{bad")
    with pytest.raises(ValueError, match="one object"):
        parse_json_override("[1, 2]")


def test_catalog_lists_per_tab():
    cat = load_catalog()
    t2i, i2i = cat.models_for("txt2img"), cat.models_for("img2img")
    assert t2i and i2i
    assert all(m["category"] == "text-to-image" for m in t2i)
    assert t2i[0].get("featured")
    fav = i2i[-1]["endpoint_id"]
    assert cat.models_for("img2img", favorites=[fav])[0]["endpoint_id"] == fav
    assert cat.price("fal-ai/flux-2-max")["kind"] == "mp_first"


def test_seeds_fold_into_the_range_the_model_takes():
    from lib_cloud_api.mapping import INT32_MAX, fit_seed

    plain = {"inputs": [{"name": "seed", "type": "integer"}]}
    assert fit_seed(plain, 1234) == 1234
    assert fit_seed(plain, 2712771268) == 2712771268 - (INT32_MAX + 1)
    assert 0 <= fit_seed(plain, 2**32 - 1) <= INT32_MAX
    ranged = {"inputs": [{"name": "seed", "type": "integer", "min": 0, "max": 999}]}
    assert fit_seed(ranged, 1500) == 500
