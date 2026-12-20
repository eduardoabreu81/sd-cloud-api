import base64

import pytest
from PIL import Image

from lib_cloud_api.fal import CloudError, FalClient, Interrupted, output_images
from lib_cloud_api.media import from_bytes, mask_to_data_uri, to_data_uri

STATUS = "https://queue.fal.run/fal-ai/flux-2-max/requests/r1/status"
RESULT = "https://queue.fal.run/fal-ai/flux-2-max/requests/r1"
CANCEL = "https://queue.fal.run/fal-ai/flux-2-max/requests/r1/cancel"
SUBMITTED = {"request_id": "r1", "status": "IN_QUEUE", "queue_position": 2, "status_url": STATUS,
             "response_url": RESULT, "cancel_url": CANCEL}


class Resp:
    def __init__(self, code=200, body=None, content=b""):
        self.status_code, self._body, self.content = code, body, content
        self.text = "" if body is None else str(body)

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class Session:
    """Answers scripted per (method, url); each call pops the next answer for that key."""

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []

    def _answer(self, method, url, **kw):
        self.calls.append((method, url, kw))
        queue = self.script[(method, url)]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def post(self, url, **kw):
        return self._answer("POST", url, **kw)

    def get(self, url, **kw):
        return self._answer("GET", url, **kw)

    def put(self, url, **kw):
        return self._answer("PUT", url, **kw)


def client(script, **kw):
    clock = iter(range(0, 100000, 1))
    return FalClient("abc", Session(script), sleep=lambda s: None, clock=lambda: next(clock), **kw)


def test_run_submits_polls_and_returns_the_output():
    output = {"images": [{"url": "https://v3.fal.media/files/x.png", "width": 1344, "height": 768}], "seed": 42}
    c = client({
        ("POST", "https://queue.fal.run/fal-ai/flux-2-max/edit"): [Resp(body=SUBMITTED)],
        ("GET", STATUS): [Resp(body={"status": "IN_QUEUE", "queue_position": 1}),
                          Resp(body={"status": "IN_PROGRESS"}), Resp(body={"status": "COMPLETED"})],
        ("GET", RESULT): [Resp(body=output)],
    })
    seen = []
    assert c.run("fal-ai/flux-2-max/edit", {"prompt": "x"}, on_status=lambda s, q: seen.append((s, q))) == output
    assert seen == [("IN_QUEUE", 1), ("IN_PROGRESS", None), ("COMPLETED", None)]
    _, _, kw = c.session.calls[0]
    assert kw["json"] == {"prompt": "x"} and kw["headers"]["Authorization"] == "Key abc"


def test_failed_request_is_completed_with_an_error():
    c = client({
        ("POST", "https://queue.fal.run/m/a"): [Resp(body=SUBMITTED)],
        ("GET", STATUS): [Resp(body={"status": "COMPLETED", "error": "Out of memory", "error_type": "runner_server_error"})],
    })
    with pytest.raises(CloudError, match=r"runner_server_error.*Out of memory"):
        c.run("m/a", {})


def test_interrupt_cancels_at_fal():
    c = client({("POST", "https://queue.fal.run/m/a"): [Resp(body=SUBMITTED)],
                ("PUT", CANCEL): [Resp(body={"status": "OK"})]})
    with pytest.raises(Interrupted):
        c.run("m/a", {}, should_stop=lambda: True)
    assert ("PUT", CANCEL) in [(m, u) for m, u, _ in c.session.calls]


def test_timeout_cancels():
    c = client({("POST", "https://queue.fal.run/m/a"): [Resp(body=SUBMITTED)],
                ("GET", STATUS): [Resp(body={"status": "IN_QUEUE"})],
                ("PUT", CANCEL): [Resp(body={"status": "OK"})]}, timeout=3)
    with pytest.raises(CloudError, match="No result after 3 s"):
        c.run("m/a", {})


@pytest.mark.parametrize("code,body,match", [
    (401, {"detail": "Invalid key"}, "rejected the API key"),
    (403, {"detail": "Spending limit reached"}, "Spending limit reached"),
    (413, None, "64 MiB"),
    (422, {"detail": [{"loc": ["body", "prompt"], "msg": "Field required", "type": "missing"}]}, "prompt: Field required"),
    (500, {"detail": "boom", "error_type": "internal_error"}, "does not charge"),
])
def test_http_errors_read_for_the_person(code, body, match):
    c = client({("POST", "https://queue.fal.run/m/a"): [Resp(code, body)]})
    with pytest.raises(CloudError, match=match):
        c.submit("m/a", {})


def test_missing_key():
    with pytest.raises(CloudError, match="No fal API key"):
        FalClient("  ", Session({}))


def test_output_images_and_downloads():
    assert output_images({"images": [{"url": "u1"}, {"nope": 1}]}) == [{"url": "u1"}]
    assert output_images({"image": {"url": "u2"}}) == [{"url": "u2"}]
    assert output_images({"text": "x"}) == []
    png = Image.new("RGB", (4, 3), (10, 20, 30))
    uri = to_data_uri(png)
    c = client({})
    assert from_bytes(c.download(uri)).size == (4, 3)


def test_mask_is_black_and_white_png():
    mask = Image.new("L", (2, 1))
    mask.putpixel((0, 0), 200)
    raw = base64.b64decode(mask_to_data_uri(mask).split(",", 1)[1])
    img = from_bytes(raw).convert("L")
    assert [img.getpixel((0, 0)), img.getpixel((1, 0))] == [255, 0]
