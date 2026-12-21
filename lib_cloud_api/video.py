"""Video files from a cloud model: saved in the webui's video folder, with the infotext in the file's metadata and
the first frame as a picture for the gallery and PNG Info.

PyAV (the "av" package, which Forge Neo and reForge install) does the work, so no ffmpeg program is needed. Without
it the clip is still saved, just without metadata or first frame.
"""

from __future__ import annotations

import io
import os
import re

from PIL import Image


def _av():
    try:
        import av

        return av
    except Exception:  # not installed, or a broken build
        return None


def first_frame(data: bytes) -> Image.Image | None:
    """The clip's first frame, or None when it cannot be decoded here."""
    av = _av()
    if av is None:
        return None
    try:
        with av.open(io.BytesIO(data)) as container:
            for frame in container.decode(video=0):
                return frame.to_image().convert("RGB")
    except Exception:
        return None
    return None


def with_comment(data: bytes, text: str) -> bytes:
    """The same clip, streams copied untouched, with `text` in its "comment" metadata (where Forge Neo's own videos
    keep their parameters). Returns the original bytes when that cannot be done."""
    av = _av()
    if av is None or not text:
        return data
    try:
        out = io.BytesIO()
        with av.open(io.BytesIO(data)) as source, av.open(out, "w", format="mp4") as target:
            target.metadata["comment"] = text
            mapping = {}
            for stream in source.streams:
                if stream.type in ("video", "audio"):
                    mapping[stream.index] = target.add_stream_from_template(stream)
            for packet in source.demux():
                if packet.dts is None or packet.stream.index not in mapping:
                    continue
                packet.stream = mapping[packet.stream.index]
                target.mux(packet)
        return out.getvalue() or data
    except Exception:
        return data


def save(data: bytes, folder: str, *, seed=None, info: str = "", save_txt: bool = False) -> str:
    """Write the clip as NNNNN-seed.mp4 in `folder` (numbered like the webui's own files) and return its path."""
    os.makedirs(folder, exist_ok=True)
    numbers = [int(m.group(1)) for name in os.listdir(folder) if (m := re.match(r"(\d{5})", name))]
    count = max(numbers, default=-1) + 1
    suffix = f"-{seed}" if seed is not None else ""
    while True:
        path = os.path.join(folder, f"{count:05}{suffix}.mp4")
        if not os.path.exists(path):
            break
        count += 1
    with open(path, "wb") as handle:
        handle.write(with_comment(data, info))
    if save_txt and info:
        with open(os.path.splitext(path)[0] + ".txt", "w", encoding="utf8") as handle:
            handle.write(info)
    return path
