"""The client against the local mock queue: the same flow it runs against fal, over real HTTP."""

import importlib
import threading
from http.server import ThreadingHTTPServer

import pytest

from lib_cloud_api.media import from_bytes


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
