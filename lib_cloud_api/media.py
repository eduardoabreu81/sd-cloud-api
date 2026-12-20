"""Pictures in and out of API calls."""

from __future__ import annotations

import base64
import io

from PIL import Image


def to_data_uri(image: Image.Image) -> str:
    """A PNG data URI, which fal's models accept for image fields."""
    if image.mode not in ("RGB", "RGBA", "L"):
        image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def mask_to_data_uri(mask: Image.Image, invert: bool = False) -> str:
    """Forge's inpaint mask (white = repaint) as a black and white PNG data URI."""
    mask = mask.convert("L")
    if invert:
        mask = Image.eval(mask, lambda v: 255 - v)
    return to_data_uri(mask.point(lambda v: 255 if v >= 128 else 0))


def from_bytes(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    return image
