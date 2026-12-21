"""A local stand-in for all six providers, for testing the extension in Forge without accounts or spending.

    python tests/mock_cloud_server.py [--port 8765] [--log requests.jsonl]

Then start Forge with these variables (any API keys) and every provider talks to the mock:

    SD_CLOUD_API_FAL_QUEUE_URL=http://127.0.0.1:8765
    SD_CLOUD_API_WAVESPEED_URL=http://127.0.0.1:8765/wavespeed   (and the same for replicate, openrouter, google, openai)

fal keeps the paths of tests/mock_fal_server.py. The others answer at /<provider>/... with the documented shapes:
WaveSpeed and Replicate list two small models each (one text-to-image, one edit), so 🔄 has something to download.
Every request body is logged with pictures shortened, as {"provider", "path", "body"}.
"""

import argparse
import base64
import json
import re
import uuid
from http.server import ThreadingHTTPServer

try:
    from tests import mock_fal_server as fal_mock
except ImportError:  # run as a script from tests/
    import mock_fal_server as fal_mock

PROVIDERS = ("wavespeed", "replicate", "openrouter", "google", "openai")
FILES = {}

WS_MODELS = [
    {"model_id": "mock-lab/mock-image", "name": "Mock Image", "base_price": 0.02, "type": "text-to-image",
     "description": "Mock text-to-image", "api_schema": {"api_schemas": [{"type": "model_run", "request_schema": {
         "required": ["prompt"], "properties": {
             "prompt": {"type": "string"}, "size": {"type": "string", "default": "1024*1024"},
             "seed": {"type": "integer", "default": -1},
             "output_format": {"type": "string", "enum": ["png", "jpeg"], "default": "jpeg"},
             "enable_sync_mode": {"type": "boolean", "default": False}}}}]}},
    {"model_id": "mock-lab/mock-image/edit", "name": "Mock Image Edit", "base_price": 0.03, "type": "image-to-image",
     "description": "Mock edit", "api_schema": {"api_schemas": [{"type": "model_run", "request_schema": {
         "required": ["prompt", "images"], "properties": {
             "prompt": {"type": "string"}, "images": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
             "size": {"type": "string"}, "seed": {"type": "integer"}}}}]}},
]


def rep_model(name, inputs, required):
    return {"owner": "mock-lab", "name": name, "is_official": name.endswith("pro"), "description": f"Mock {name}",
            "latest_version": {"id": f"v-{name}", "openapi_schema": {"components": {"schemas": {
                "Input": {"required": required, "properties": inputs},
                "aspect_ratio": {"type": "string", "enum": ["1:1", "16:9", "9:16", "4:3", "3:4"]},
                "Output": {"type": "array", "items": {"type": "string", "format": "uri"}}}}}}}


REP_COLLECTIONS = {
    "text-to-image": [rep_model("mock-flux-pro", {
        "prompt": {"type": "string", "x-order": 0},
        "aspect_ratio": {"allOf": [{"$ref": "#/components/schemas/aspect_ratio"}], "default": "1:1", "x-order": 1},
        "num_outputs": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1, "x-order": 2},
        "seed": {"type": "integer", "x-order": 3},
        "go_fast": {"type": "boolean", "default": True, "x-order": 4},
        "disable_safety_checker": {"type": "boolean", "default": False, "x-order": 5}}, ["prompt"])],
    "image-editing": [rep_model("mock-kontext", {
        "prompt": {"type": "string", "x-order": 0},
        "input_image": {"type": "string", "format": "uri", "x-order": 1},
        "seed": {"type": "integer", "x-order": 2}}, ["prompt", "input_image"])],
}


def size_from(body: dict) -> dict:
    """A body fal_mock.size_of understands."""
    out = dict(body)
    size = body.get("size")
    if isinstance(size, str):
        m = re.fullmatch(r"(\d+)\s*[x*]\s*(\d+)", size)
        if m:
            out["image_size"] = {"width": int(m.group(1)), "height": int(m.group(2))}
    config = (body.get("generationConfig") or {}).get("imageConfig") or {}
    if config.get("aspectRatio"):
        out["aspect_ratio"] = config["aspectRatio"]
    return out


class Handler(fal_mock.Handler):
    def _route(self):
        parts = self.path.split("?")[0].strip("/").split("/", 1)
        if parts[0] in PROVIDERS:
            return parts[0], "/" + (parts[1] if len(parts) > 1 else "")
        return None, self.path

    def _body(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if "multipart/form-data" in self.headers.get("Content-Type", ""):
            return {"multipart": len(raw)}
        try:
            return json.loads(raw or b"{}")
        except ValueError:
            return {"raw": len(raw)}

    def _log(self, provider, path, body):
        if self.log_path:
            with fal_mock.LOCK, open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"provider": provider, "path": path, "body": fal_mock.shorten(body)}) + "\n")

    def _authorized(self, provider):
        if provider == "google":
            return bool(self.headers.get("x-goog-api-key"))
        return self.headers.get("Authorization", "").startswith("Bearer ")

    def _png(self, data: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _store(self, provider, model, body, count) -> list:
        ids = []
        for i in range(count):
            fid = uuid.uuid4().hex[:12]
            FILES[fid] = fal_mock.picture(f"{provider} {model}", size_from(body), i)
            ids.append(fid)
        return ids

    # ---- POST ----
    def do_POST(self):
        provider, path = self._route()
        if provider is None:
            return super().do_POST()
        body = self._body()
        if not self._authorized(provider):
            return self._json(401, {"error": {"message": "Missing key"}, "detail": "Missing key", "message": "no key"})
        self._log(provider, path, body)
        base = f"{self._base()}/{provider}"
        if provider == "wavespeed":
            if path == "/api/v3/media/uploads":
                fid = uuid.uuid4().hex[:12]
                return self._json(200, {"code": 200, "data": {
                    "download_url": f"{base}/files/{fid}.png",
                    "upload": {"method": "PUT", "url": f"{base}/put/{fid}", "headers": {"Content-Type": "image/png"}}}})
            model = path.removeprefix("/api/v3/")
            fid = self._store(provider, model, body, 1)[0]
            tid = uuid.uuid4().hex[:12]
            fal_mock.STATE[tid] = {"polls": 0, "outputs": [f"{base}/files/{fid}.png"]}
            return self._json(200, {"code": 200, "data": {"id": tid, "model": model, "status": "created",
                                                          "urls": {"get": f"{base}/api/v3/predictions/{tid}/result"}}})
        if provider == "replicate":
            if path == "/v1/files":
                fid = uuid.uuid4().hex[:12]
                return self._json(201, {"id": fid, "urls": {"get": f"{base}/v1/files/{fid}"}})
            if path.endswith("/cancel"):
                return self._json(200, {"status": "canceled"})
            model = path.removeprefix("/v1/models/").removesuffix("/predictions") if "/models/" in path else body.get("version")
            inputs = body.get("input") or {}
            ids = self._store(provider, model, inputs, int(inputs.get("num_outputs", 1) or 1))
            pid = uuid.uuid4().hex[:12]
            fal_mock.STATE[pid] = {"polls": 0, "outputs": [f"{base}/files/{f}.png" for f in ids]}
            return self._json(201, {"id": pid, "status": "starting", "urls": {
                "get": f"{base}/v1/predictions/{pid}", "cancel": f"{base}/v1/predictions/{pid}/cancel"}})
        if provider == "openrouter":
            n = int(body.get("n", 1) or 1)
            data = [{"b64_json": base64.b64encode(FILES[f]).decode()}
                    for f in self._store(provider, body.get("model"), body, n)]
            return self._json(200, {"created": 0, "data": data, "usage": {"cost": 0.01 * n}})
        if provider == "google":
            model = path.split("/models/")[-1].split(":")[0]
            fid = self._store(provider, model, body, 1)[0]
            return self._json(200, {"candidates": [{"content": {"parts": [
                {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(FILES[fid]).decode()}}]},
                "finishReason": "STOP"}]})
        if provider == "openai":
            n = int(body.get("n", 1) or 1)
            data = [{"b64_json": base64.b64encode(FILES[f]).decode()}
                    for f in self._store(provider, body.get("model"), body, n)]
            return self._json(200, {"created": 0, "data": data, "usage": {"output_tokens": 1000 * n}})
        return self._json(404, {"error": {"message": "unknown path"}})

    # ---- GET ----
    def do_GET(self):
        provider, path = self._route()
        if provider is None:
            return super().do_GET()
        m = re.fullmatch(r"/files/(\w+)\.png", path)
        if m:
            return self._png(FILES.get(m.group(1)) or fal_mock.picture(provider, {}, 0))
        if provider == "openrouter" and path.startswith("/api/v1/images/models"):
            return self._json(200, {"data": []} if path.endswith("models") else {"endpoints": []})
        if not self._authorized(provider):
            return self._json(401, {"message": "Missing key", "detail": "Missing key"})
        if provider == "wavespeed":
            if path == "/api/v3/models":
                return self._json(200, {"code": 200, "message": "success", "data": WS_MODELS})
            tid = path.split("/")[-2]
            job = fal_mock.STATE.get(tid)
            if not job:
                return self._json(404, {"code": 404, "message": "no task"})
            job["polls"] += 1
            done = job["polls"] >= 2
            return self._json(200, {"code": 200, "data": {"id": tid, "status": "completed" if done else "processing",
                                                          "outputs": job["outputs"] if done else []}})
        if provider == "replicate":
            if path.startswith("/v1/collections/"):
                slug = path.split("/")[-1]
                return self._json(200, {"name": slug, "slug": slug, "models": REP_COLLECTIONS.get(slug, [])})
            pid = path.split("/")[-1]
            job = fal_mock.STATE.get(pid)
            if not job:
                return self._json(404, {"detail": "Not found"})
            job["polls"] += 1
            done = job["polls"] >= 2
            return self._json(200, {"id": pid, "status": "succeeded" if done else "processing",
                                    "output": job["outputs"] if done else None})
        return self._json(404, {"error": {"message": "unknown path"}})

    def do_PUT(self):
        provider, path = self._route()
        if provider is None:
            return super().do_PUT()
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        m = re.fullmatch(r"/put/(\w+)", path)
        if m:
            FILES[m.group(1)] = raw
            return self._json(200, {})
        return self._json(404, {})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log", default=None, help="append each request body (JSON lines) to this file")
    args = parser.parse_args()
    Handler.log_path = args.log
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"mock cloud providers on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
