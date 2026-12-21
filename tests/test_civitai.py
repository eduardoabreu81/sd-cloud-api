import pytest

from lib_cloud_api import catalog as catalog_module
from lib_cloud_api.describe import describe
from lib_cloud_api.errors import CloudError, Interrupted
from lib_cloud_api.mapping import ForgeInputs, map_native, plan_slots, usable_in
from lib_cloud_api.providers import civitai
from tests.fakes import Resp, Session

SDXL_AIR = "urn:air:sdxl:checkpoint:civitai:1025051@2728617"
API = civitai.API
SITE = civitai.SITE
PNG = b"\x89PNG fake"


def ticks():
    clock = iter(range(0, 100000))
    return {"sleep": lambda s: None, "clock": lambda: next(clock)}


# ---- references ----

@pytest.mark.parametrize("text, expected", [
    ("urn:air:sdxl:checkpoint:civitai:1@2", ("air", "urn:air:sdxl:checkpoint:civitai:1@2")),
    ("2619830@3139645", ("model_version", (2619830, 3139645))),
    ("2619830", ("model", 2619830)),
    ("https://civitai.com/models/2619830/turbo-anima?modelVersionId=3139645", ("model_version", (2619830, 3139645))),
    ("civitai.red/models/2619830", ("model", 2619830)),
    ("https://civitai.com/api/download/models/3139645", ("version", 3139645)),
    ("anime girl", ("query", "anime girl")),
])
def test_parse_ref(text, expected):
    assert civitai.parse_ref(text) == expected


def test_lora_lines_round_trip_and_skip_comments():
    text = civitai.lora_line("urn:air:sdxl:lora:civitai:1@2", 0.8, "My LoRA · v1") + "\n# a note\n\n12@34\n"
    assert civitai.parse_lora_lines(text) == [("urn:air:sdxl:lora:civitai:1@2", 0.8, "My LoRA · v1"),
                                              ("12@34", 1.0, "")]


def test_split_lora_tags_cleans_the_prompt():
    clean, tags = civitai.split_lora_tags("a cat, <lora:anime_style:0.7>, sitting <lora:detail>")
    assert clean == "a cat, sitting"
    assert tags == [("anime_style", 0.7), ("detail", 1.0)]


def test_sampler_and_schedule_names():
    assert civitai.sampler_for("Euler a") == "euler_a"
    assert civitai.sampler_for("DPM++ 2M") == "dpm++2m"
    assert civitai.sampler_for("DPM++ 2M SDE") is None
    assert civitai.schedule_for("Karras") == "karras"
    assert civitai.schedule_for("Automatic") is None


def test_entry_builds_the_air_from_the_base_model_and_skips_other_families():
    v = {"id": 2940478, "name": "v1", "baseModel": "Illustrious"}
    e = civitai.entry_from_version(v, {"id": 376130, "name": "Nova"}, "checkpoint")
    assert e["air"] == "urn:air:sdxl:checkpoint:civitai:376130@2940478" and e["title"] == "Nova · v1"
    lora = civitai.entry_from_version(dict(v, baseModel="Anima"), {"id": 5, "name": "L"}, "lora")
    assert lora["air"] == "urn:air:anima:lora:civitai:5@2940478"
    assert civitai.entry_from_version(dict(v, baseModel="Chroma"), {"id": 1}, "checkpoint") is None


# ---- models and the request ----

def sdxl():
    return civitai.model_entry(SDXL_AIR, "Illustrij · v21", "Illustrious")


def test_model_maps_forge_controls_and_sampler_is_not_ignored():
    m = sdxl()
    mapping = map_native(m, ForgeInputs(prompt="a cat", negative_prompt="blurry", width=1000, height=1000, seed=5,
                                        batch_size=3, steps=25, cfg_scale=6))
    assert mapping.args["num_images"] == 3 and mapping.args["num_inference_steps"] == 25
    assert usable_in(m, "txt2img") and usable_in(m, "img2img")
    assert not plan_slots(m, "txt2img").slots
    d = describe(m, "txt2img")
    assert "Ignored: nothing" in d["mapping"] and "**Sampling method** → sampleMethod" in d["mapping"]


def test_step_input_txt2img_and_img2img():
    m = sdxl()
    args = {"prompt": "a cat", "negative_prompt": "x", "width": 1000, "height": 1000, "num_inference_steps": 20,
            "guidance_scale": 6, "seed": 1, "num_images": 2, "strength": 0.6, "sampleMethod": "euler_a",
            "clipSkip": 2, "loras": {}}
    data = civitai.step_input(m, args)
    assert data["operation"] == "createImage" and "strength" not in data and "loras" not in data
    assert data["checkpointModel"] == SDXL_AIR and data["ecosystem"] == "sdxl" and data["engine"] == "sdcpp"
    assert data["width"] == 992 and data["negativePrompt"] == "x" and data["cfgScale"] == 6   # multiple of 16
    assert data["quantity"] == 2 and "clipSkip" not in data   # SDXL: left to Civitai (clip skip 1 gave noise)
    sd1 = civitai.model_entry("urn:air:sd1:checkpoint:civitai:4384@128713", "DreamShaper · 8", "SD 1.5")
    assert civitai.step_input(sd1, args)["clipSkip"] == 2
    data = civitai.step_input(m, dict(args, image_url="data:image/png;base64,AA"))
    assert data["operation"] == "createVariant" and data["image"].startswith("data:") and data["strength"] == 0.6


def test_flux_takes_the_model_as_diffusion_model_and_no_clip_skip():
    m = civitai.model_entry("urn:air:flux1:checkpoint:civitai:618692@691639", "FLUX", "Flux.1 D")
    data = civitai.step_input(m, {"prompt": "p", "clipSkip": 2, "width": 700, "height": 1024})
    assert data["diffusionModel"].startswith("urn:air:flux1") and "clipSkip" not in data
    assert data["width"] == 832   # Flux.1 takes 832 to 1216


def test_workflow_pays_blue_only_unless_mature_is_allowed():
    blue = civitai.workflow(sdxl(), {"prompt": "p"}, mature=False)
    assert blue["currencies"] == ["blue"] and blue["allowMatureContent"] is False and blue["upgradeMode"] == "manual"
    yellow = civitai.workflow(sdxl(), {"prompt": "p"}, mature=True)
    assert yellow["currencies"] == ["blue", "yellow"] and yellow["allowMatureContent"] is True


# ---- the client ----

def workflow_answer(status, images=(), tx=3):
    return {"id": "w1", "status": status, "transactions": {"list": [{"type": "debit", "amount": tx,
                                                                      "accountType": "blue"}],
                                                           "insufficientBuzz": False},
            "steps": [{"input": {"seed": 7}, "output": {"images": list(images), "errors": []}}]}


def test_run_polls_downloads_and_says_what_it_spent():
    session = Session({
        ("POST", f"{API}/v2/consumer/workflows?wait=0"): [Resp(200, workflow_answer("unassigned"))],
        ("GET", f"{API}/v2/consumer/workflows/w1"): [Resp(200, workflow_answer("processing")),
                                                     Resp(200, workflow_answer("succeeded", [
                                                         {"url": "https://blob/1.png", "available": True},
                                                         {"url": None, "available": False}]))],
        ("GET", "https://blob/1.png"): [Resp(200, content=PNG)],
    })
    client = civitai.Client("k", 600, session, **ticks())
    result = client.run(sdxl(), {"prompt": "p", "num_images": 2})
    assert result.images == [PNG] and result.seed == 7
    assert "3 blue Buzz spent" in result.note and "1 picture(s) withheld" in result.note
    sent = session.sent("POST", f"{API}/v2/consumer/workflows?wait=0")[0]["json"]
    assert sent["currencies"] == ["blue"] and sent["steps"][0]["$type"] == "imageGen"


def test_run_with_every_picture_withheld_is_an_error():
    session = Session({
        ("POST", f"{API}/v2/consumer/workflows?wait=0"): [Resp(200, workflow_answer("succeeded", [
            {"url": None, "available": False}]))],
    })
    with pytest.raises(CloudError, match="no picture.*withheld.*blue Buzz"):
        civitai.Client("k", 600, session, **ticks()).run(sdxl(), {"prompt": "p"})


def test_run_without_enough_buzz_says_so():
    answer = workflow_answer("unassigned")
    answer["transactions"]["insufficientBuzz"] = True
    session = Session({("POST", f"{API}/v2/consumer/workflows?wait=0"): [Resp(200, answer)]})
    with pytest.raises(CloudError, match="not enough Buzz"):
        civitai.Client("k", 600, session, **ticks()).run(sdxl(), {"prompt": "p"})


def test_interrupt_cancels_the_workflow():
    session = Session({
        ("POST", f"{API}/v2/consumer/workflows?wait=0"): [Resp(200, workflow_answer("unassigned"))],
        ("DELETE", f"{API}/v2/consumer/workflows/w1"): [Resp(204)],
    })
    with pytest.raises(Interrupted, match="cancelled at Civitai"):
        civitai.Client("k", 600, session, **ticks()).run(sdxl(), {"prompt": "p"}, should_stop=lambda: True)
    assert session.sent("DELETE", f"{API}/v2/consumer/workflows/w1")


def test_estimate_reads_cost_and_a_missing_payment():
    paid = {"cost": {"total": 3}, "transactions": {"list": [], "insufficientBuzz": False}}
    session = Session({("POST", f"{API}/v2/consumer/workflows?whatif=true"): [Resp(200, paid),
                                                                              Resp(200, {"cost": {"total": 3},
                                                                                         "transactions": None})]})
    client = civitai.Client("k", 60, session)
    assert client.estimate(sdxl(), {"prompt": "p"}) == {"buzz": 3.0, "insufficient": False, "spent": "3 Buzz"}
    assert client.estimate(sdxl(), {"prompt": "p"})["insufficient"] is True


def test_balance():
    session = Session({("GET", civitai.BUZZ_URL): [Resp(200, {"result": {"data": {"json": {
        "blue": 16585, "green": 12, "yellow": 5112}}}})]})
    assert civitai.Client("k", 60, session).balance() == {"blue": 16585, "green": 12, "yellow": 5112}


# ---- the site: links with many versions ----

def site_model():
    return {"id": 7001, "name": "Mock", "type": "Checkpoint", "modelVersions": [
        {"id": 3, "name": "v3", "baseModel": "Illustrious"},
        {"id": 2, "name": "v2", "baseModel": "Illustrious", "supportsGeneration": False},
        {"id": 1, "name": "v1", "baseModel": "Illustrious"}]}


def test_a_model_link_lists_every_generatable_version_newest_first():
    session = Session({("GET", f"{SITE}/models/7001"): [Resp(200, site_model())]})
    found = civitai.Site(None, session).resolve("https://civitai.com/models/7001/mock")
    assert [e["version_id"] for e in found] == [3, 1]


def test_a_version_link_puts_that_version_first():
    session = Session({("GET", f"{SITE}/models/7001"): [Resp(200, site_model())]})
    found = civitai.Site(None, session).resolve("https://civitai.com/models/7001?modelVersionId=1")
    assert [e["version_id"] for e in found] == [1, 3]


def test_remember_keeps_local_first_and_favorites(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog_module, "CACHE_DIR", str(tmp_path))
    catalog_module._cache.clear()
    first = {"air": SDXL_AIR, "title": "Illustrij · v21", "base_model": "Illustrious", "model_id": 1025051}
    cat = civitai.remember([first])
    assert [m["endpoint_id"] for m in cat.models][:2] == [civitai.LOCAL, SDXL_AIR]
    other = dict(first, air="urn:air:sd1:checkpoint:civitai:4384@128713", title="DreamShaper · 8")
    cat = civitai.remember([other], favorites=[SDXL_AIR])
    assert {m["endpoint_id"] for m in cat.models} == {civitai.LOCAL, SDXL_AIR, other["air"]}
    assert cat.get(civitai.LOCAL)["civitai"]["local"] is True
    catalog_module._cache.clear()
