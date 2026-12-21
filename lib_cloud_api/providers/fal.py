"""fal.ai: the queue client in lib_cloud_api/fal.py behind the common provider interface."""

from __future__ import annotations

from ..fal import FalClient, output_images, output_videos
from .base import Provider, Result, is_video, result_from, wire_args


class Client:
    def __init__(self, key: str, timeout: float, session=None, **kwargs):
        self.fal = FalClient(key, session, timeout=timeout, **kwargs)

    def run(self, model: dict, args: dict, *, on_status=None, should_stop=None) -> Result:
        def report(status, position):
            if on_status:
                on_status({"IN_QUEUE": "queued", "IN_PROGRESS": "running"}.get(status, "downloading"), position)

        result = self.fal.run(model["endpoint_id"], wire_args(model, args), on_status=report, should_stop=should_stop)
        found = output_videos(result) if is_video(model) else output_images(result)
        if on_status:
            on_status("downloading", None)
        return result_from(model, [self.fal.download(f["url"]) for f in found], model.get("title", model["endpoint_id"]),
                           seed=result.get("seed"))


PROVIDER = Provider(
    id="fal", label="fal", key_setting="cloud_api_fal_key", env=("FAL_KEY",), catalog="bundled", refresh=False,
    key_for_catalog=False, site="https://fal.ai/models", make_client=lambda key, timeout: Client(key, timeout),
    price_note="fal lists no price this extension can read; check it on fal's model page.", video=True)
