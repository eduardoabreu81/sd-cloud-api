"""A local stand-in for fal's queue API, for testing the extension in Forge without an account or spending.

Run it, then start Forge with SD_CLOUD_API_FAL_QUEUE_URL=http://127.0.0.1:8765 and any API key:

    python tests/mock_fal_server.py [--port 8765] [--log requests.jsonl]

It follows the documented flow (submit -> status_url / response_url / cancel_url; IN_QUEUE, IN_PROGRESS, COMPLETED)
and answers with PNGs drawn on the spot, sized from the request and labelled with the model and prompt. Every request
body is appended to the log (pictures shortened), so a test can check exactly what the extension sends.
"""

import argparse
import io
import json
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image, ImageDraw

STATE = {}
LOCK = threading.Lock()
PRESETS = {"square_hd": (1024, 1024), "square": (512, 512), "portrait_4_3": (768, 1024), "portrait_16_9": (576, 1024),
           "landscape_4_3": (1024, 768), "landscape_16_9": (1024, 576)}


def size_of(body: dict) -> tuple[int, int]:
    size = body.get("image_size")
    if isinstance(size, dict):
        return int(size.get("width", 1024)), int(size.get("height", 1024))
    if isinstance(size, str) and size in PRESETS:
        return PRESETS[size]
    if "width" in body and "height" in body:
        return int(body["width"]), int(body["height"])
    ratio = body.get("aspect_ratio")
    if isinstance(ratio, str) and ":" in ratio:
        a, b = (float(x) for x in ratio.split(":"))
        return (1024, round(1024 * b / a)) if a >= b else (round(1024 * a / b), 1024)
    return 1024, 1024


def shorten(value):
    if isinstance(value, str) and value.startswith("data:image/"):
        return f"<picture {len(value)} chars>"
    if isinstance(value, list):
        return [shorten(v) for v in value]
    if isinstance(value, dict):
        return {k: shorten(v) for k, v in value.items()}
    return value


def picture(model: str, body: dict, index: int) -> bytes:
    w, h = size_of(body)
    w, h = max(64, min(w, 2048)), max(64, min(h, 2048))
    hue = (sum(map(ord, model)) * 37 + index * 50) % 255
    img = Image.new("RGB", (w, h), (40 + hue // 3, 60, 90 + hue // 2))
    draw = ImageDraw.Draw(img)
    lines = [f"mock fal: {model}", f"{w}x{h}  seed {body.get('seed', '-')}  #{index + 1}",
             str(body.get("prompt", ""))[:80]]
    for i, line in enumerate(lines):
        draw.text((16, 16 + i * 18), line, fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    log_path = None

    def log_message(self, *_args):
        pass

    def _json(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _base(self):
        return f"http://{self.headers.get('Host')}"

    def do_POST(self):
        model = self.path.strip("/")
        # read the body before any answer: closing with unread bytes resets the connection on Windows
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if not self.headers.get("Authorization", "").startswith("Key "):
            return self._json(401, {"detail": "Missing key"})
        rid = uuid.uuid4().hex[:12]
        owner_app = "/".join(model.split("/")[:2])
        with LOCK:
            STATE[rid] = {"model": model, "body": body, "polls": 0, "cancelled": False}
        if self.log_path:
            with LOCK, open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"model": model, "body": shorten(body)}) + "\n")
        base = f"{self._base()}/{owner_app}/requests/{rid}"
        self._json(200, {"request_id": rid, "status": "IN_QUEUE", "queue_position": 1, "status_url": f"{base}/status",
                         "response_url": base, "cancel_url": f"{base}/cancel"})

    def do_GET(self):
        m = re.fullmatch(r"/files/(\w+)_(\d+)\.png", self.path)
        if m:
            job = STATE.get(m.group(1))
            if not job:
                return self._json(404, {"detail": "no such file"})
            data = picture(job["model"], job["body"], int(m.group(2)))
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        m = re.fullmatch(r"/[^/]+/[^/]+/requests/(\w+)(/status)?", self.path.split("?")[0])
        if not m or m.group(1) not in STATE:
            return self._json(404, {"detail": "Request not found"})
        job = STATE[m.group(1)]
        if m.group(2):
            job["polls"] += 1
            if job["cancelled"]:
                return self._json(200, {"status": "COMPLETED", "error": "Cancelled", "error_type": "client_cancelled"})
            status = ["IN_QUEUE", "IN_PROGRESS", "COMPLETED"][min(job["polls"] - 1, 2)]
            return self._json(200, {"status": status, **({"queue_position": 0} if status == "IN_QUEUE" else {})})
        count = int(job["body"].get("num_images", 1) or 1)
        w, h = size_of(job["body"])
        images = [{"url": f"{self._base()}/files/{m.group(1)}_{i}.png", "width": w, "height": h,
                   "content_type": "image/png"} for i in range(count)]
        self._json(200, {"images": images, "seed": job["body"].get("seed", 1234), "prompt": job["body"].get("prompt", "")})

    def do_PUT(self):
        m = re.fullmatch(r"/[^/]+/[^/]+/requests/(\w+)/cancel", self.path)
        if m and m.group(1) in STATE:
            STATE[m.group(1)]["cancelled"] = True
            return self._json(202, {"status": "CANCELLATION_REQUESTED"})
        self._json(404, {"status": "NOT_FOUND"})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log", default=None, help="append each request body (JSON lines) to this file")
    args = parser.parse_args()
    Handler.log_path = args.log
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"mock fal queue on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
