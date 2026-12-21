import base64
import io

import pytest
from PIL import Image

from lib_cloud_api import http, providers
from lib_cloud_api.errors import CloudError, Interrupted
from lib_cloud_api.mapping import ForgeInputs, map_native, plan_slots, usable_in
from lib_cloud_api.providers import google, openai, openrouter, replicate, wavespeed
from lib_cloud_api.providers.base import wire_args
from lib_cloud_api.providers.schema import convert, rename, tabs_for
from tests.fakes import Resp, Session


def png(color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return buf.getvalue()


PNG = png()
URI = "data:image/png;base64," + base64.b64encode(PNG).decode()


def ticks():
    clock = iter(range(0, 100000))
    return {"sleep": lambda s: None, "clock": lambda: next(clock)}


# ---- registry and keys ----

def test_split_key_reads_old_bare_endpoints_as_fal():
    assert providers.split_key("fal-ai/flux/dev") == ("fal", "fal-ai/flux/dev")
    assert providers.split_key("openai:gpt-image-2") == ("openai", "gpt-image-2")
    assert providers.split_key("") == ("fal", "")
    assert list(providers.PROVIDERS) == ["fal", "wavespeed", "replicate", "openrouter", "google", "openai", "civitai",
                                         "novelai"]


def test_the_video_switch_lists_only_providers_with_videos():
    assert [p.id for p in providers.for_kind("video")] == ["fal", "wavespeed", "replicate", "openrouter", "google"]
    assert len(providers.for_kind("image")) == len(providers.PROVIDERS)


def test_client_without_key_says_where_to_put_it():
    with pytest.raises(CloudError, match="Settings → Cloud API.*OPENAI_API_KEY"):
        providers.get("openai").client("", 60)


def test_wire_args_renames_and_formats():
    model = {"inputs": [{"name": "image_size", "wire": "size", "wire_format": "star"},
                        {"name": "enable_safety_checker", "wire": "disable_safety_checker", "wire_format": "invert"},
                        {"name": "num_images", "wire": "n"}]}
    out = wire_args(model, {"image_size": {"width": 1024, "height": 768}, "enable_safety_checker": True,
                            "num_images": 2, "extra": 1})
    assert out == {"size": "1024*768", "disable_safety_checker": False, "n": 2, "extra": 1}


def test_blocking_stops_waiting_on_interrupt():
    import threading

    gate = threading.Event()
    with pytest.raises(Interrupted, match="may still be charged"):
        http.blocking(lambda: gate.wait(5), lambda: True, what="X")
    gate.set()
    assert http.blocking(lambda: 7, lambda: False, what="X") == 7


def test_check_writes_provider_messages():
    with pytest.raises(CloudError, match="Acme rejected the API key"):
        http.check(Resp(401, {"error": {"message": "bad"}}), "Acme", "generate")
    with pytest.raises(CloudError, match=r"Acme failed to generate \(503\): busy"):
        http.check(Resp(503, {"message": "busy"}), "Acme", "generate")


# ---- JSON Schema conversion ----

def test_schema_conversion_finds_pictures_and_renames():
    props = {"prompt": {"type": "string"}, "image": {"type": "string", "format": "uri"},
             "images": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
             "mask": {"type": "string", "format": "uri"}, "num_outputs": {"type": "integer", "minimum": 1, "maximum": 4},
             "disable_safety_checker": {"type": "boolean", "default": False},
             "aspect_ratio": {"allOf": [{"$ref": "#/components/schemas/aspect_ratio"}], "default": "1:1"},
             "video": {"type": "string", "format": "uri"}}
    refs = {"aspect_ratio": {"type": "string", "enum": ["1:1", "16:9"]}}
    inputs = rename([convert(n, p, n == "prompt", lambda r: refs[r.rsplit("/", 1)[-1]]) for n, p in props.items()])
    by = {i["name"]: i for i in inputs}
    assert by["image_url"]["wire"] == "image" and by["image_url"]["media_kind"] == "image"
    assert by["image_urls"]["is_list"] and by["image_urls"]["max"] == 4
    assert by["mask_url"]["wire"] == "mask"
    assert by["num_images"]["max"] == 4
    assert by["enable_safety_checker"]["default"] is True and by["enable_safety_checker"]["wire_format"] == "invert"
    assert by["aspect_ratio"]["enum"] == ["1:1", "16:9"]
    assert by["video"]["media_kind"] == "video"
    assert tabs_for("text-to-image", inputs) == ["txt2img", "img2img"]
    assert tabs_for("image-to-image", inputs) == ["img2img"]


# ---- WaveSpeed ----

WS_ENTRY = {"model_id": "bytedance/seedream-v4/edit", "name": "Seedream V4 Edit", "base_price": 0.027,
            "type": "image-to-image", "api_schema": {"api_schemas": [{"type": "model_run", "request_schema": {
                "required": ["prompt", "images"],
                "properties": {"prompt": {"type": "string"}, "images": {"type": "array", "items": {"type": "string"}},
                               "size": {"type": "string", "default": "2048*2048"}, "seed": {"type": "integer"},
                               "enable_sync_mode": {"type": "boolean"}}}}]}}
WS = "https://api.wavespeed.ai"


def test_wavespeed_normalize():
    model = wavespeed.normalize(WS_ENTRY)
    by = {i["name"]: i for i in model["inputs"]}
    assert model["tabs"] == ["img2img"] and model["price"] == {"kind": "image", "usd": 0.027}
    assert by["image_urls"]["wire"] == "images" and by["image_urls"]["required"]
    assert by["image_size"]["wire_format"] == "star" and "enable_sync_mode" not in by
    assert usable_in(model, "img2img") and not usable_in(model, "txt2img")
    video = wavespeed.normalize({**WS_ENTRY, "type": "text-to-video"})
    assert video["output"] == "video" and video["category"] == "text-to-video"
    assert video["price"]["kind"] == "per_second"
    assert wavespeed.normalize({**WS_ENTRY, "type": "video-to-video"}) is None


def test_wavespeed_uploads_pictures_submits_and_polls():
    model = wavespeed.normalize(WS_ENTRY)
    session = Session({
        ("POST", f"{WS}/api/v3/media/uploads"): [Resp(body={"code": 200, "data": {
            "download_url": "https://cdn/x.png", "upload": {"method": "PUT", "url": "https://put/x", "headers": {}}}})],
        ("PUT", "https://put/x"): [Resp(200)],
        ("POST", f"{WS}/api/v3/bytedance/seedream-v4/edit"): [Resp(body={"code": 200, "data": {
            "id": "t1", "status": "created", "urls": {"get": f"{WS}/api/v3/predictions/t1/result"}}})],
        ("GET", f"{WS}/api/v3/predictions/t1/result"): [
            Resp(body={"code": 200, "data": {"status": "processing"}}),
            Resp(body={"code": 200, "data": {"status": "completed", "outputs": ["https://cdn/out.png"]}})],
        ("GET", "https://cdn/out.png"): [Resp(content=PNG)],
    })
    client = wavespeed.Client("k", 60, session, **ticks())
    phases = []
    result = client.run(model, {"prompt": "a red fox", "image_urls": [URI, URI],
                                "image_size": {"width": 1024, "height": 1024}},
                        on_status=lambda ph, pos: phases.append(ph))
    assert result.images == [PNG]
    body = session.sent("POST", f"{WS}/api/v3/bytedance/seedream-v4/edit")[0]["json"]
    assert body == {"prompt": "a red fox", "images": ["https://cdn/x.png", "https://cdn/x.png"], "size": "1024*1024"}
    assert len(session.sent("POST", f"{WS}/api/v3/media/uploads")) == 1  # the same picture goes up once
    assert "running" in phases and phases[-1] == "downloading"


def test_wavespeed_failure_and_interrupt():
    model = wavespeed.normalize(WS_ENTRY)
    script = {("POST", f"{WS}/api/v3/bytedance/seedream-v4/edit"): [Resp(body={"data": {"id": "t1"}})],
              ("GET", f"{WS}/api/v3/predictions/t1/result"): [Resp(body={"data": {"status": "failed",
                                                                                 "error": "NSFW"}})]}
    with pytest.raises(CloudError, match="failed.*NSFW"):
        wavespeed.Client("k", 60, Session(script), **ticks()).run(model, {"prompt": "x"})
    with pytest.raises(Interrupted, match="no cancel"):
        wavespeed.Client("k", 60, Session(script), **ticks()).run(model, {"prompt": "x"}, should_stop=lambda: True)


# ---- Replicate ----

REP_MODEL = {"owner": "black-forest-labs", "name": "flux-dev", "is_official": True, "description": "FLUX dev",
             "latest_version": {"id": "v1", "openapi_schema": {"components": {"schemas": {
                 "Input": {"required": ["prompt"], "properties": {
                     "prompt": {"type": "string", "x-order": 0},
                     "image": {"type": "string", "format": "uri", "x-order": 1},
                     "prompt_strength": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.8, "x-order": 2},
                     "num_outputs": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1, "x-order": 3},
                     "seed": {"type": "integer", "x-order": 4}}},
                 "Output": {"type": "array", "items": {"type": "string", "format": "uri"}}}}}}}
REP = "https://api.replicate.com"


def test_replicate_normalize_offers_both_tabs_when_the_picture_is_optional():
    model = replicate.normalize(REP_MODEL, "text-to-image")
    names = [i["name"] for i in model["inputs"]]
    assert names == ["prompt", "image_url", "strength", "num_images", "seed"]
    assert model["tabs"] == ["txt2img", "img2img"] and model["official"]
    mapping = map_native(model, ForgeInputs(tab="img2img", init_images=1, batch_size=3, denoising_strength=0.4))
    assert mapping.args["strength"] == 0.4 and mapping.args["num_images"] == 3 and mapping.media == {"image_url": ["init"]}


def test_replicate_runs_official_models_and_downloads():
    model = replicate.normalize(REP_MODEL, "text-to-image")
    get = f"{REP}/v1/predictions/p1"
    session = Session({
        ("POST", f"{REP}/v1/models/black-forest-labs/flux-dev/predictions"): [
            Resp(201, {"id": "p1", "status": "starting", "urls": {"get": get, "cancel": get + "/cancel"}})],
        ("GET", get): [Resp(body={"status": "processing"}),
                       Resp(body={"status": "succeeded", "output": ["https://replicate.delivery/a.png"]})],
        ("GET", "https://replicate.delivery/a.png"): [Resp(content=PNG)],
    })
    result = replicate.Client("t", 60, session, **ticks()).run(model, {"prompt": "fox", "image_url": URI,
                                                                        "num_images": 1, "strength": 0.5})
    assert result.images == [PNG]
    body = session.sent("POST", f"{REP}/v1/models/black-forest-labs/flux-dev/predictions")[0]["json"]
    assert body == {"input": {"prompt": "fox", "image": URI, "num_outputs": 1, "prompt_strength": 0.5}}
    assert "Authorization" not in session.sent("GET", "https://replicate.delivery/a.png")[0]["headers"]


def test_replicate_community_models_use_the_version_and_big_pictures_go_up_as_files():
    model = {**replicate.normalize(REP_MODEL, "text-to-image"), "official": False}
    big = "data:image/png;base64," + "A" * (replicate.DATA_URI_LIMIT + 4)
    client = replicate.Client("t", 60, Session({("POST", f"{REP}/v1/files"): [
        Resp(201, {"urls": {"get": f"{REP}/v1/files/f1"}})]}), **ticks())
    url, payload = client.body(model, {"prompt": "x", "image_url": big})
    assert url == f"{REP}/v1/predictions" and payload["version"] == "v1"
    assert payload["input"]["image"] == f"{REP}/v1/files/f1"


def test_replicate_interrupt_cancels():
    model = replicate.normalize(REP_MODEL, "text-to-image")
    get = f"{REP}/v1/predictions/p1"
    session = Session({("POST", f"{REP}/v1/models/black-forest-labs/flux-dev/predictions"): [
        Resp(201, {"status": "starting", "urls": {"get": get, "cancel": get + "/cancel"}})],
        ("POST", get + "/cancel"): [Resp(200, {})]})
    with pytest.raises(Interrupted):
        replicate.Client("t", 60, session, **ticks()).run(model, {"prompt": "x"}, should_stop=lambda: True)
    assert session.sent("POST", get + "/cancel")


# ---- OpenRouter ----

OR_ENTRY = {"id": "black-forest-labs/flux-3-1-image", "name": "Black Forest Labs: FLUX 3.1",
            "supported_parameters": {"aspect_ratio": {"type": "enum", "values": ["1:1", "16:9", "auto"]},
                                     "resolution": {"type": "enum", "values": ["1K", "2K"]},
                                     "quality": {"type": "enum", "values": ["low", "high"]},
                                     "n": {"type": "range", "min": 1, "max": 4},
                                     "input_references": {"type": "range", "min": 0, "max": 8},
                                     "seed": {"type": "boolean"}}}
OR_PRICING = [{"billable": "output_image", "unit": "image", "cost_usd": 0.01, "variant": "low_1k"},
              {"billable": "output_image", "unit": "image", "cost_usd": 0.05, "variant": "high_2k"}]


def test_openrouter_normalize_and_price():
    model = openrouter.normalize(OR_ENTRY, [{"pricing": OR_PRICING, "provider_name": "BFL"}])
    assert model["title"] == "FLUX 3.1" and model["lab"] == "Black Forest Labs"
    assert model["tabs"] == ["txt2img", "img2img"] and model["price"]["kind"] == "by_tags"
    by = {i["name"]: i for i in model["inputs"]}
    assert by["image_urls"]["wire"] == "input_references" and by["num_images"]["wire"] == "n"
    assert [s.name for s in plan_slots(model, "txt2img").slots] == ["quality"]
    assert map_native(model, ForgeInputs(seed=9)).args["seed"] == 9
    price, note = openrouter.price_from_endpoint([{"billable": "output_image", "unit": "token", "cost_usd": 3e-05}])
    assert price is None and "tokens" in note


def test_openrouter_request_and_answer():
    model = openrouter.normalize(OR_ENTRY)
    session = Session({("POST", "https://openrouter.ai/api/v1/images"): [Resp(body={
        "data": [{"b64_json": base64.b64encode(PNG).decode()}], "usage": {"cost": 0.05}})]})
    result = openrouter.Client("k", 60, session).run(model, {"prompt": "fox", "image_urls": [URI], "num_images": 1,
                                                              "aspect_ratio": "16:9"})
    assert result.images == [PNG] and "0.0500" in result.note
    sent = session.sent("POST", "https://openrouter.ai/api/v1/images")[0]
    assert sent["json"] == {"prompt": "fox", "n": 1, "aspect_ratio": "16:9", "model": OR_ENTRY["id"],
                            "response_format": "b64_json",
                            "input_references": [{"type": "image_url", "image_url": {"url": URI}}]}
    assert sent["headers"]["Authorization"] == "Bearer k"


def test_openrouter_no_credit():
    model = openrouter.normalize(OR_ENTRY)
    session = Session({("POST", "https://openrouter.ai/api/v1/images"): [Resp(402, {"error": {"message": "x"}})]})
    with pytest.raises(CloudError, match="no credit left"):
        openrouter.Client("k", 60, session).run(model, {"prompt": "fox"})


# ---- Google ----

def test_google_body_and_answer():
    from lib_cloud_api.catalog import load_catalog

    model = load_catalog("google").get("gemini-3.1-flash-image")
    mapping = map_native(model, ForgeInputs(tab="img2img", width=1344, height=768, seed=5, init_images=1))
    assert mapping.args["aspect_ratio"] == "16:9" and mapping.args["resolution"] == "2K"
    body = google.Client.body(model, {**mapping.args, "image_urls": [URI]})
    parts = body["contents"][0]["parts"]
    assert parts[0] == {"text": ""} and parts[1]["inline_data"]["mime_type"] == "image/png"
    assert body["generationConfig"]["imageConfig"] == {"aspectRatio": "16:9", "imageSize": "2K"}
    assert body["generationConfig"]["seed"] == 5
    answer = {"candidates": [{"content": {"parts": [{"text": "here"}, {"inlineData": {
        "mimeType": "image/png", "data": base64.b64encode(PNG).decode()}}]}, "finishReason": "STOP"}]}
    url = f"{google.API}/v1beta/models/gemini-3.1-flash-image:generateContent"
    session = Session({("POST", url): [Resp(body=answer)]})
    assert google.Client("k", 60, session).run(model, {"prompt": "fox"}).images == [PNG]
    assert session.sent("POST", url)[0]["headers"]["x-goog-api-key"] == "k"


def test_google_safety_block_reads_well():
    with pytest.raises(CloudError, match="safety filter"):
        google.read_images({"candidates": [{"finishReason": "IMAGE_SAFETY", "content": {"parts": []}}]}, "NB")
    with pytest.raises(CloudError, match="without a picture.*The model said: no"):
        google.read_images({"candidates": [{"content": {"parts": [{"text": "no"}]}}]}, "NB")


# ---- OpenAI ----

def test_openai_snap_size():
    assert openai.snap_size(1024, 1024) == (1024, 1024)
    w, h = openai.snap_size(512, 512)
    assert w * h >= openai.MIN_PIXELS and w % 16 == 0 and w == h
    w, h = openai.snap_size(4096, 4096)
    assert w * h <= openai.MAX_PIXELS and max(w, h) <= 3840
    for size in ((3000, 500), (500, 3000), (777, 333), (4000, 1200)):
        w, h = openai.snap_size(*size)
        assert w % 16 == 0 and h % 16 == 0 and max(w, h) <= 3840
        assert openai.MIN_PIXELS <= w * h <= openai.MAX_PIXELS and max(w / h, h / w) <= 3


def test_openai_generations_and_edits():
    from lib_cloud_api.catalog import load_catalog

    model = load_catalog("openai").get("gpt-image-2.6-flare")
    path, body = openai.Client.request(model, {"prompt": "fox", "image_size": {"width": 512, "height": 512},
                                               "num_images": 2, "quality": "high"})
    assert path == "/v1/images/generations" and body["n"] == 2 and body["model"] == "gpt-image-2.6-flare"
    assert body["size"] == "816x816"
    path, body = openai.Client.request(model, {"prompt": "fox", "image_urls": [URI], "mask_url": URI})
    assert path == "/v1/images/edits"
    assert body["images"] == [{"image_url": URI}] and body["mask"] == {"image_url": URI}
    old = load_catalog("openai").get("gpt-image-2")
    mapping = map_native(old, ForgeInputs(width=1344, height=768))
    assert mapping.args["image_size"] == "1536x1024"


def test_openai_moderation_message():
    from lib_cloud_api.catalog import load_catalog

    model = load_catalog("openai").get("gpt-image-2.5-flare")
    session = Session({("POST", f"{openai.API}/v1/images/generations"): [
        Resp(400, {"error": {"message": "Your request was rejected by the safety system.", "code": "moderation_blocked"}})]})
    with pytest.raises(CloudError, match="rejected the request.*safety system"):
        openai.Client("k", 60, session).run(model, {"prompt": "x"})


def test_wavespeed_titles_read_well_when_the_api_repeats_the_id():
    from lib_cloud_api.providers.wavespeed import _title, readable_title

    assert readable_title("wavespeed-ai/flux-2-klein-4b/text-to-image") == "Flux 2 Klein 4B"
    assert readable_title("alibaba/qwen-image-3.0-pro/edit") == "Qwen Image 3.0 Pro Edit"
    assert _title({"name": "wavespeed-ai/z-image/turbo"}, "wavespeed-ai/z-image/turbo") == "Z Image Turbo"
    assert _title({"name": "Z-Image Turbo"}, "wavespeed-ai/z-image/turbo") == "Z-Image Turbo"
