import io
import zipfile

import pytest

from lib_cloud_api.catalog import load_catalog
from lib_cloud_api.describe import describe
from lib_cloud_api.errors import CloudError
from lib_cloud_api.mapping import ForgeInputs, map_native, plan_slots, usable_in
from lib_cloud_api.providers import novelai
from tests.fakes import Resp, Session

API = novelai.API


def model(model_id="nai-diffusion-4-5-full"):
    return load_catalog("novelai").get(model_id)


# ---- prompts ----

@pytest.mark.parametrize("text, numeric, expected", [
    ("1girl, (red hair:1.2), blue eyes", True, "1girl, 1.2::red hair::, blue eyes"),
    ("1girl, (red hair:1.2), blue eyes", False, "1girl, {{{{red hair}}}}, blue eyes"),
    ("(smile), [frown]", True, "{{smile}}, [[frown]]"),
    ("(sad:0.9)", False, "[[sad]]"),
    ("(tag:1.0)", True, "tag"),
    ("pocky \\(food\\)", True, "pocky (food)"),
])
def test_weights_to_novelai(text, numeric, expected):
    assert novelai.to_nai(text, numeric) == expected


def test_character_lines_with_positions():
    base, chars = novelai.split_characters("2girls, cafe\nCHAR:B3:black hair\nCHAR:0.8,0.2:blonde hair\nCHAR:red eyes")
    assert base == "2girls, cafe"
    assert [c["prompt"] for c in chars] == ["black hair", "blonde hair", "red eyes"]
    assert chars[0]["center"] == {"x": 0.3, "y": 0.5} and chars[1]["center"] == {"x": 0.8, "y": 0.2}
    assert chars[2]["placed"] is False


def test_sizes():
    assert novelai.snap_size(1000, 1500) == (960, 1472)
    assert novelai.snap_size(2048, 2048) == (1728, 1728)
    w, h = novelai.free_size(1216, 1216)
    assert w * h <= novelai.FREE_AREA and w % 64 == 0 and h % 64 == 0
    assert novelai.free_size(832, 1216) == (832, 1216)
    assert novelai.is_free(832, 1216, 28, 1) and not novelai.is_free(832, 1216, 29, 1)
    assert not novelai.is_free(832, 1216, 28, 2) and not novelai.is_free(1216, 1216, 28, 1)


# ---- the catalog and the request ----

def test_catalog_models_use_forge_controls():
    m = model()
    assert usable_in(m, "txt2img") and usable_in(m, "img2img")
    labels = [s.label for s in plan_slots(m, "txt2img").slots]
    assert labels == ["Quality tags", "Variety Boost", "Negative preset", "CFG rescale", "Noise"]
    d = describe(m, "txt2img")
    assert "**Sampling method** → sampler" in d["mapping"] and "Sampling method" not in d["mapping"].split("Ignored")[1]


def test_payload_v45_txt2img():
    m = model()
    args = map_native(m, ForgeInputs(prompt="1girl, (smile:1.1)\nCHAR:B3:black hair", negative_prompt="blurry",
                                     width=832, height=1216, seed=7, steps=28, cfg_scale=5)).args
    args.update(sampler="k_dpmpp_2m", noise_schedule="karras", uc_preset="Light", quality_tags=True)
    body = novelai.payload(m, args)
    p = body["parameters"]
    assert body["action"] == "generate" and body["model"] == "nai-diffusion-4-5-full"
    assert body["input"] == "1girl, 1.1::smile::, very aesthetic, masterpiece, no text"
    assert p["negative_prompt"].startswith("lowres, artistic error, scan artifacts") and p["negative_prompt"].endswith(", blurry")
    assert p["ucPreset"] == 1 and p["sampler"] == "k_dpmpp_2m" and p["noise_schedule"] == "karras"
    assert (p["width"], p["height"], p["steps"], p["scale"], p["seed"]) == (832, 1216, 28, 5.0, 7)
    caption = p["v4_prompt"]["caption"]
    assert caption["base_caption"] == body["input"] and caption["char_captions"][0]["char_caption"] == "black hair"
    assert p["v4_prompt"]["use_coords"] is True and p["v4_negative_prompt"]["caption"]["base_caption"] == p["negative_prompt"]


def test_payload_inpaint_uses_the_inpainting_model_and_v3_braces():
    m = model("nai-diffusion-3")
    args = {"prompt": "(cat:1.2)", "image_url": "data:image/png;base64,AAAA", "mask_url": "data:image/png;base64,BBBB",
            "strength": 0.6, "sampler": "ddim", "uc_preset": "None", "quality_tags": False}
    body = novelai.payload(m, args)
    p = body["parameters"]
    assert body["action"] == "infill" and body["model"] == "nai-diffusion-3-inpainting"
    assert body["input"] == "{{{{cat}}}}" and p["image"] == "AAAA" and p["mask"] == "BBBB"
    assert p["sampler"] == "k_euler" and p["ucPreset"] == 3 and p["negative_prompt"] == ""
    assert "v4_prompt" not in p


def test_payload_medium_runs_as_on_the_site():
    body = novelai.payload(model("nai-diffusion-5-full-medium"), {"prompt": "x", "num_inference_steps": 40})
    p = body["parameters"]
    assert p["steps"] == 14 and p["sampler"] == "k_euler_ancestral" and p["noise_schedule"] == "karras"
    assert p["negative_prompt"] == ""


# ---- the client ----

def zipped(*pictures):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for i, data in enumerate(pictures):
            archive.writestr(f"image_{i}.png", data)
    return buf.getvalue()


def test_run_unzips_the_pictures():
    session = Session({("POST", f"{API}/ai/generate-image"): [Resp(201, content=zipped(b"a", b"b"))]})
    result = novelai.Client("k", 60, session).run(model(), {"prompt": "x", "num_images": 2, "width": 1000,
                                                            "height": 1216, "seed": 3})
    assert result.images == [b"a", b"b"] and result.seed == 3 and "960x1216" in result.note
    sent = session.sent("POST", f"{API}/ai/generate-image")[0]
    assert sent["headers"]["Authorization"] == "Bearer k" and sent["json"]["parameters"]["n_samples"] == 2


def test_run_errors_say_what_happened():
    session = Session({("POST", f"{API}/ai/generate-image"): [Resp(401, {"message": "Invalid token"})]})
    with pytest.raises(CloudError, match="rejected the key.*Invalid token"):
        novelai.Client("k", 60, session).run(model(), {"prompt": "x"})
    session = Session({("POST", f"{API}/ai/generate-image"): [Resp(201, content=b"not a zip")]})
    with pytest.raises(CloudError, match="without pictures"):
        novelai.Client("k", 60, session).run(model(), {"prompt": "x"})


def test_trial_account_gets_a_clear_message():
    session = Session({("POST", f"{API}/ai/generate-image"): [Resp(403, {"statusCode": 403,
                                                                         "message": "Captcha is required for trial generation"})]})
    with pytest.raises(CloudError, match="free trial works only on novelai.net"):
        novelai.Client("k", 60, session).run(model(), {"prompt": "x"})


def test_subscription():
    body = {"active": True, "perks": {"unlimitedMaxPriority": True},
            "trainingStepsLeft": {"fixedTrainingStepsLeft": 900, "purchasedTrainingSteps": 100},
            "usage": {"percent": 40, "isNegative": False}}
    session = Session({("GET", f"{API}/user/subscription"): [Resp(200, body)]})
    assert novelai.Client("k", 60, session).subscription() == {"opus": True, "anlas": 1000, "v5_left": 40}
