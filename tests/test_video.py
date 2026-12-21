import base64

import pytest

from lib_cloud_api import video
from lib_cloud_api.catalog import Catalog
from lib_cloud_api.costs import run_estimate
from lib_cloud_api.errors import CloudError, Interrupted
from lib_cloud_api.mapping import ForgeInputs, map_native, plan_slots, resolution_choice, slot_args, usable_in
from lib_cloud_api.pricing import estimate, parse_video_pricing, video_seconds
from lib_cloud_api.providers import fal as fal_provider
from lib_cloud_api.providers import google, openrouter, replicate, wavespeed
from tests.fakes import Resp, Session

MP4 = b"\x00\x00\x00\x18ftypmp42fake-clip"


def ticks():
    clock = iter(range(0, 100000))
    return {"sleep": lambda s: None, "clock": lambda: next(clock)}


VIDEO_MODEL = {"endpoint_id": "lab/clip", "title": "Clip", "category": "text-to-video", "output": "video",
               "tabs": ["txt2img", "img2img"],
               "inputs": [{"name": "prompt", "type": "string", "required": True},
                          {"name": "image_url", "type": "string", "media_kind": "image", "wire": "image"},
                          {"name": "duration", "type": "enum", "enum": [5, 8], "default": 5},
                          {"name": "resolution", "type": "enum", "enum": ["480p", "720p", "1080p"]},
                          {"name": "generate_audio", "type": "boolean", "default": True}]}


# ---- prices ----

@pytest.mark.parametrize("note, asked, usd", [
    ("Billing is calculated per second of video generated: $0.05 at 480p, $0.10 at 720p, and $0.20 at 1080p. "
     "A 5-second video costs $0.25, $0.50, or $1.00, respectively.", {"resolution": "720p"}, 0.10),
    ("Video costs $0.05 per second at 480p, $0.06 per second at 768p, $0.13 per second at 2K and $0.16 per second "
     "at 4K.", {"resolution": "720p"}, 0.06),
    ("At an output resolution of 480p, every second costs $0.05, and at 720p, every second costs $0.07.",
     {"resolution": "480p"}, 0.05),
    ("For every second of video you generate you will be charged $0.20 without audio or $0.40 with audio for 720p "
     "or 1080p. At 4k, you will be charged $0.40 per second without audio, or $0.60 with.",
     {"resolution": "1080p", "generate_audio": False}, 0.20),
    ("For every second of video you generate you will be charged $0.20 without audio or $0.40 with audio for 720p "
     "or 1080p. At 4k, you will be charged $0.40 per second without audio, or $0.60 with.",
     {"resolution": "4k", "generate_audio": True}, 0.60),
    ("For every second of video you generated, you will be charged $0.42 regardless of whether audio is on or off.",
     {}, 0.42),
])
def test_per_second_notes(note, asked, usd):
    price = parse_video_pricing(note)
    assert estimate(price, width=1, height=1, images=1, args={"duration": "5s", **asked}) == pytest.approx(usd * 5)


def test_notes_that_are_not_per_second_give_no_estimate():
    assert parse_video_pricing("Your request will cost $0.0016 per megapixel of generated video data") is None
    assert parse_video_pricing("For 5s video your request will cost $0.35.") is None
    assert parse_video_pricing(None) is None


def test_video_seconds_reads_every_form():
    assert video_seconds({"duration": 8}) == 8
    assert video_seconds({"duration": "8s"}) == 8
    assert video_seconds({"duration": "5"}) == 5
    assert video_seconds({}, VIDEO_MODEL) == 5
    assert video_seconds({}) is None


def test_openrouter_skus_in_cents_and_dollars():
    price, _note = openrouter.video_price({"cents_per_second_output_low_720p": "10", "cents_per_second_output_high_720p": "12",
                                          "cents_per_second_reference_low_720p": "11", "video_input_seconds": "0.08"})
    assert price["rates"] == [[["720p", "low"], 0.1], [["720p", "high"], 0.12]]
    price, _ = openrouter.video_price({"duration_seconds_with_audio": "0.40", "duration_seconds_with_audio_4k": "0.60",
                                       "duration_seconds_without_audio": "0.20"})
    assert estimate(price, width=1, height=1, images=1,
                    args={"duration": 5, "resolution": "720p", "generate_audio": True}) == pytest.approx(2.0)
    assert openrouter.video_price({"video_tokens": "0.0000117"}) == (None, "")


# ---- catalogs and mapping ----

def test_openrouter_video_models():
    entry = {"id": "google/veo-3.1-lite", "name": "Google: Veo 3.1 Lite", "supported_resolutions": ["720p", "1080p"],
             "supported_aspect_ratios": ["16:9", "9:16"], "supported_durations": [4, 6, 8],
             "supported_frame_images": ["first_frame", "last_frame"], "generate_audio": True, "seed": True,
             "required_input_modalities": ["text"], "supported_tasks": ["generate"],
             "pricing_skus": {"duration_seconds_with_audio": "0.08"}}
    model = openrouter.normalize_video(entry)
    names = [i["name"] for i in model["inputs"]]
    assert model["output"] == "video" and model["tabs"] == ["txt2img", "img2img"]
    assert {"image_url", "last_frame", "duration", "generate_audio", "seed", "resolution"} <= set(names)
    assert next(i for i in model["inputs"] if i["name"] == "duration")["default"] == 4
    assert openrouter.normalize_video({**entry, "required_input_modalities": ["audio"]}) is None
    assert openrouter.normalize_video({**entry, "supported_tasks": ["edit"]}) is None


def test_video_and_image_lists_stay_apart():
    image = {"endpoint_id": "lab/pic", "title": "Pic", "category": "text-to-image", "tabs": ["txt2img"],
             "inputs": [{"name": "prompt", "type": "string", "required": True}]}
    cat = Catalog({"models": [image, VIDEO_MODEL]})
    assert [m["endpoint_id"] for m in cat.models_for("txt2img")] == ["lab/pic"]
    assert [m["endpoint_id"] for m in cat.models_for("txt2img", kind="video")] == ["lab/clip"]


def test_fal_video_categories_choose_the_tab():
    t2v = {"endpoint_id": "fal/t2v", "category": "text-to-video", "output": "video",
           "inputs": [{"name": "prompt", "type": "string", "required": True}]}
    i2v = {"endpoint_id": "fal/i2v", "category": "image-to-video", "output": "video",
           "inputs": [{"name": "prompt", "type": "string"},
                      {"name": "image_url", "type": "string", "media_kind": "image", "required": True}]}
    assert usable_in(t2v, "txt2img") and not usable_in(t2v, "img2img")
    assert usable_in(i2v, "img2img") and not usable_in(i2v, "txt2img")


def test_video_resolutions_name_the_short_side():
    assert resolution_choice(["480p", "720p", "1080p"], 1280, 720) == "720p"
    assert resolution_choice(["480p", "720p", "1080p"], 1920, 1080) == "1080p"
    assert resolution_choice(["1K", "2K"], 1344, 768) == "2K"
    assert map_native(VIDEO_MODEL, ForgeInputs(width=832, height=480)).args["resolution"] == "480p"


def test_duration_goes_out_as_a_number_even_at_its_default():
    plan = plan_slots(VIDEO_MODEL, "txt2img")
    slot = next(s for s in plan.slots if s.name == "duration")
    assert slot.choices == ["5", "8"] and slot.default == "5"
    assert slot_args(plan, {"duration": "5"}) == {"duration": 5}
    assert slot_args(plan, {"duration": "8"}) == {"duration": 8}


def test_a_video_without_estimate_always_asks():
    unpriced = run_estimate(VIDEO_MODEL, None, tab="txt2img", width=1280, height=720, batch_size=1, batch_count=1)
    assert unpriced["confirm"] and unpriced["message"].startswith("1 video of 5 s")
    priced = run_estimate(VIDEO_MODEL, {"kind": "per_second", "usd": 0.01}, tab="txt2img", width=1280, height=720,
                          batch_size=1, batch_count=1, options={"duration": 8})
    assert priced["usd"] == pytest.approx(0.08) and not priced["confirm"]


# ---- clients ----

def test_wavespeed_returns_the_clip():
    root = "https://api.wavespeed.ai"
    session = Session({
        ("POST", f"{root}/api/v3/lab/clip"): [Resp(200, {"code": 200, "data": {"id": "t1"}})],
        ("GET", f"{root}/api/v3/predictions/t1/result"): [
            Resp(200, {"code": 200, "data": {"status": "processing"}}),
            Resp(200, {"code": 200, "data": {"status": "completed", "outputs": ["https://cdn.example/clip.mp4"]}})],
        ("GET", "https://cdn.example/clip.mp4"): [Resp(200, content=MP4)],
    })
    result = wavespeed.Client("k", 60, session, **ticks()).run(VIDEO_MODEL, {"prompt": "a cellist", "duration": 5})
    assert result.videos == [MP4] and result.images == []


def test_replicate_returns_the_clip():
    root = "https://api.replicate.com"
    model = {**VIDEO_MODEL, "official": True}
    session = Session({
        ("POST", f"{root}/v1/models/lab/clip/predictions"): [Resp(201, {
            "status": "starting", "urls": {"get": f"{root}/v1/predictions/p1", "cancel": f"{root}/v1/predictions/p1/cancel"}})],
        ("GET", f"{root}/v1/predictions/p1"): [Resp(200, {"status": "succeeded", "output": "https://replicate.delivery/c.mp4"})],
        ("GET", "https://replicate.delivery/c.mp4"): [Resp(200, content=MP4)],
    })
    result = replicate.Client("k", 60, session, **ticks()).run(model, {"prompt": "x"})
    assert result.videos == [MP4]


def test_fal_reads_the_video_object():
    class FakeFal:
        def run(self, endpoint, args, on_status=None, should_stop=None):
            return {"video": {"url": "https://fal.media/clip.mp4"}, "seed": 7}

        def download(self, url):
            return MP4

    client = fal_provider.Client.__new__(fal_provider.Client)
    client.fal = FakeFal()
    result = client.run(VIDEO_MODEL, {"prompt": "x"})
    assert result.videos == [MP4] and result.seed == 7


def test_openrouter_video_job():
    root = "https://openrouter.ai"
    model = openrouter.normalize_video({"id": "lab/clip", "name": "Lab: Clip", "supported_durations": [5],
                                        "supported_frame_images": ["first_frame"], "required_input_modalities": ["text"]})
    session = Session({
        ("POST", f"{root}/api/v1/videos"): [Resp(202, {"id": "j1", "polling_url": f"{root}/api/v1/videos/j1",
                                                      "status": "pending"})],
        ("GET", f"{root}/api/v1/videos/j1"): [
            Resp(200, {"id": "j1", "status": "in_progress"}),
            Resp(200, {"id": "j1", "status": "completed", "unsigned_urls": [f"{root}/api/v1/videos/j1/content?index=0"],
                       "usage": {"cost": 0.25}})],
        ("GET", f"{root}/api/v1/videos/j1/content?index=0"): [Resp(200, content=MP4)],
    })
    client = openrouter.Client("k", 600, session)
    result = client.run_video(model, {"prompt": "a cellist", "image_url": "data:image/png;base64,AAAA", "duration": 5},
                              sleep=lambda s: None)
    body = session.sent("POST", f"{root}/api/v1/videos")[0]["json"]
    assert body["frame_images"] == [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"},
                                     "frame_type": "first_frame"}]
    assert body["model"] == "lab/clip" and body["duration"] == 5
    assert result.videos == [MP4] and "0.2500" in result.note
    assert session.sent("GET", f"{root}/api/v1/videos/j1/content?index=0")[0]["headers"]["Authorization"] == "Bearer k"


def test_openrouter_video_failure_and_interrupt():
    root = "https://openrouter.ai"
    model = {**VIDEO_MODEL, "endpoint_id": "lab/clip"}
    failed = Session({("POST", f"{root}/api/v1/videos"): [Resp(202, {"id": "j2", "status": "failed",
                                                                     "error": "rejected by moderation"})]})
    with pytest.raises(CloudError, match="moderation"):
        openrouter.Client("k", 600, failed).run_video(model, {"prompt": "x"}, sleep=lambda s: None)
    pending = Session({("POST", f"{root}/api/v1/videos"): [Resp(202, {"id": "j3", "status": "pending"})]})
    with pytest.raises(Interrupted, match="no cancel"):
        openrouter.Client("k", 600, pending).run_video(model, {"prompt": "x"}, should_stop=lambda: True,
                                                       sleep=lambda s: None)


def test_google_omni_body_and_answer():
    model = {"endpoint_id": "gemini-omni-1.2-flash", "title": "Omni", "output": "video",
             "inputs": [{"name": "prompt", "type": "string"}, {"name": "image_url", "media_kind": "image"},
                        {"name": "duration", "type": "enum", "enum": [5]}]}
    body = google.Client.video_body(model, {"prompt": "waves", "image_url": "data:image/png;base64,AAAA",
                                            "duration": 5, "aspect_ratio": "9:16", "resolution": "720p"})
    assert body["response_format"] == {"type": "video", "aspect_ratio": "9:16", "resolution": "720p", "duration": "5s"}
    assert body["input"][1] == {"type": "image", "data": "AAAA", "mime_type": "image/png"}
    answer = {"steps": [{"content": [{"type": "text", "text": "ok"},
                                     {"type": "video", "mime_type": "video/mp4", "data": base64.b64encode(MP4).decode()}]}]}
    root = "https://generativelanguage.googleapis.com"
    session = Session({("POST", f"{root}/v1beta/interactions"): [Resp(200, answer)]})
    assert google.Client("k", 600, session).run(model, {"prompt": "waves", "duration": 5}).videos == [MP4]


# ---- saving ----

def test_saving_numbers_files_and_writes_the_text(tmp_path):
    (tmp_path / "00004-1.mp4").write_bytes(b"x")
    path = video.save(MP4, str(tmp_path), seed=42, info="prompt\nSeed: 42", save_txt=True)
    assert path.endswith("00005-42.mp4")
    assert (tmp_path / "00005-42.txt").read_text(encoding="utf8") == "prompt\nSeed: 42"
    assert open(path, "rb").read().startswith(b"\x00\x00\x00")


def test_reforge_video_tab_refusal_is_skipped_only_for_cloud_jobs(monkeypatch):
    import sys
    import types

    from lib_cloud_api import forge

    calls = []
    media_tabs = types.SimpleNamespace(refusal=lambda tabname, p: calls.append(tabname) or "load a video model")
    monkeypatch.setitem(sys.modules, "modules", types.SimpleNamespace(ui_media_tabs=media_tabs))
    monkeypatch.setitem(sys.modules, "modules.ui_media_tabs", media_tabs)
    monkeypatch.setattr(forge, "has_preset_registry", lambda: False)

    class Script:
        args_from, args_to = 2, 5

        def title(self):
            return forge.TITLE

    def processing(enabled, key):
        return types.SimpleNamespace(scripts=types.SimpleNamespace(alwayson_scripts=[Script()]),
                                     script_args=[None, None, enabled, key, ""])

    forge.patch_media_refusal()
    forge.patch_media_refusal()  # twice: wrapped once
    assert media_tabs.refusal("video", processing(True, "wavespeed:lab/clip")) is None
    assert media_tabs.refusal("video", processing(False, "wavespeed:lab/clip")) == "load a video model"
    assert media_tabs.refusal("video", processing(True, "")) == "load a video model"
    assert media_tabs.refusal("audio", processing(True, "wavespeed:lab/clip")) == "load a video model"
    assert calls == ["video", "video", "audio"]
