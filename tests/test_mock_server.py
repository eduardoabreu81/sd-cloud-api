"""The client against the local mock queue: the same flow it runs against fal, over real HTTP."""

import base64
import importlib
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from lib_cloud_api.media import from_bytes
from tests.test_providers import PNG


@pytest.fixture()
def mock_queue(monkeypatch, tmp_path):
    mock = importlib.import_module("tests.mock_fal_server")
    mock.Handler.log_path = str(tmp_path / "requests.jsonl")
    server = ThreadingHTTPServer(("127.0.0.1", 0), mock.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    import lib_cloud_api.fal as fal

    monkeypatch.setattr(fal, "QUEUE_URL", f"http://127.0.0.1:{server.server_port}")
    yield fal, tmp_path / "requests.jsonl"
    server.shutdown()


def test_client_runs_against_the_mock(mock_queue):
    fal, log = mock_queue
    client = fal.FalClient("test-key", poll_interval=0.01)
    result = client.run("fal-ai/flux-2-max/edit", {"prompt": "a fox", "image_size": {"width": 640, "height": 384},
                                                    "num_images": 2, "image_urls": ["data:image/png;base64,AAAA"]})
    pics = fal.output_images(result)
    assert len(pics) == 2
    img = from_bytes(client.download(pics[0]["url"]))
    assert img.size == (640, 384)
    logged = log.read_text(encoding="utf-8")
    assert '"model": "fal-ai/flux-2-max/edit"' in logged and "<picture 26 chars>" in logged


def test_mock_rejects_a_missing_key(mock_queue):
    fal, _ = mock_queue
    client = fal.FalClient("x", poll_interval=0.01)
    client.headers.pop("Authorization")
    with pytest.raises(fal.CloudError, match="rejected the API key"):
        client.submit("fal-ai/flux/dev", {"prompt": "x"})


@pytest.fixture()
def mock_cloud(monkeypatch, tmp_path):
    mock = importlib.import_module("tests.mock_cloud_server")
    mock.Handler.log_path = str(tmp_path / "requests.jsonl")
    server = ThreadingHTTPServer(("127.0.0.1", 0), mock.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root = f"http://127.0.0.1:{server.server_port}"
    for provider in mock.PROVIDERS:
        monkeypatch.setenv(f"SD_CLOUD_API_{provider.upper()}_URL", f"{root}/{provider}")
    yield tmp_path / "requests.jsonl"
    server.shutdown()


def test_every_provider_runs_against_the_mock(mock_cloud):
    from lib_cloud_api import providers
    from lib_cloud_api.catalog import load_catalog

    pic = "data:image/png;base64," + base64.b64encode(PNG).decode()
    ws = providers.get("wavespeed")
    ws_models = {m["endpoint_id"]: m for m in ws.fetch("k")["models"]}
    rep_models = {m["endpoint_id"]: m for m in providers.get("replicate").fetch("k")["models"]}
    jobs = [
        ("wavespeed", ws_models["mock-lab/mock-image/edit"], {"prompt": "fox", "image_urls": [pic],
                                                              "image_size": {"width": 640, "height": 384}}),
        ("replicate", rep_models["mock-lab/mock-flux-pro"], {"prompt": "fox", "num_images": 2,
                                                              "enable_safety_checker": False}),
        ("replicate", rep_models["mock-lab/mock-kontext"], {"prompt": "fox", "image_url": pic}),
        ("openrouter", load_catalog("openrouter").get("black-forest-labs/flux-3-1-image"),
         {"prompt": "fox", "num_images": 2, "image_urls": [pic]}),
        ("google", load_catalog("google").get("gemini-nano-banana-3"), {"prompt": "fox", "aspect_ratio": "16:9"}),
        ("openai", load_catalog("openai").get("gpt-image-2.6-flare"), {"prompt": "fox", "image_urls": [pic]}),
    ]
    for provider_id, model, args in jobs:
        client = providers.get(provider_id).make_client("k", 30)
        if hasattr(client, "poll_interval"):
            client.poll_interval = 0.01
        result = client.run(model, args)
        expected = args.get("num_images", 1)
        assert len(result.images) == expected, provider_id
        assert from_bytes(result.images[0]).size[0] >= 64
    logged = [json.loads(line) for line in mock_cloud.read_text(encoding="utf-8").splitlines()]
    rep = next(e for e in logged if e["provider"] == "replicate" and "mock-flux-pro" in e["path"])
    assert rep["body"]["input"]["disable_safety_checker"] is True and rep["body"]["input"]["num_outputs"] == 2
    ws_edit = next(e for e in logged if e["provider"] == "wavespeed" and e["path"].endswith("/edit"))
    assert ws_edit["body"]["size"] == "640*384" and ws_edit["body"]["images"][0].endswith(".png")
