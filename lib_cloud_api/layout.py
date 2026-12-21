"""Layouts written in the prompt, moved to the field the cloud model reads them from.

Regional Boxes writes layouts into the prompt in the form each local model was trained on. Some hosted models take
the same information in a field of their own instead, so this module reads the layout out of the prompt and builds
that field:

- Coordinates (FLUX 3 / Klein in Regional Boxes): a JSON list in the prompt, boxes on a 0-1000 grid as
  [top, left, bottom, right]. Layout items {"id", "bbox", "desc"}; box edits {"id", "from": "target" |
  "ref_image_N", "src_bbox", "tgt_bbox", "desc"}. Goes to `bounding_boxes` (FLUX 3, FLUX 3.1 and Klein on fal:
  {label, description, box | source_image_index + source_box + target_box}, edges as fractions) or to `regions`
  (Krea v3 Edit: {image_idx, x, y, width, height, label, note} on the reference pictures).
- VGL (Bria FIBO, as fibo2-forge-neo takes it in the prompt): a JSON object as the whole prompt. Goes to `vgl`
  (FIBO 2) or `structured_prompt` (FIBO 1.x).

Layouts that hosted models read in the prompt itself (MOSS-Image, Ideogram) are left where they are.
sd-dynamic-prompts may strip the braces of a coordinates list; that form is read too (as Regional Boxes does).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .mapping import inputs_by_name

_LIST_START = re.compile(r'\[\s*\{?\s*"id"\s*:')
VGL_KEYS = frozenset({"short_description", "objects", "background_setting", "lighting", "aesthetics", "style_medium",
                      "photographic_characteristics", "text_render", "artistic_style", "context"})


@dataclass
class LayoutResult:
    prompt: str
    args: dict = field(default_factory=dict)
    uses: list = field(default_factory=list)      # (what was read, the field it went to)
    dropped: list = field(default_factory=list)   # box ids this model cannot take


# ---- reading the prompt ----

def _scan_to_close(text: str, start: int, open_ch: str, close_ch: str) -> int | None:
    """Index just past the bracket that closes the one at `start`, skipping JSON strings."""
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
    return None


class _StrippedReader:
    """A coordinates list whose braces sd-dynamic-prompts took out: ["id": "a", "bbox": [..], "desc": "..", "id": ...]."""

    def __init__(self, text: str, at: int):
        self.text, self.i = text, at

    def _space(self):
        while self.i < len(self.text) and self.text[self.i].isspace():
            self.i += 1

    def _string(self) -> str:
        start = self.i
        self.i += 1
        while self.i < len(self.text):
            c = self.text[self.i]
            self.i += 2 if c == "\\" else 1
            if c == '"':
                return json.loads(self.text[start:self.i])
        raise ValueError("unterminated string")

    def _value(self):
        self._space()
        c = self.text[self.i] if self.i < len(self.text) else ""
        if c == '"':
            return self._string()
        if c == "[":
            end = _scan_to_close(self.text, self.i, "[", "]")
            if end is None:
                raise ValueError("unclosed list")
            value = json.loads(self.text[self.i:end])
            self.i = end
            return value
        m = re.match(r"true|false|null|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", self.text[self.i:])
        if not m:
            raise ValueError("not a value")
        self.i += len(m.group(0))
        return json.loads(m.group(0))

    def items(self) -> list:
        if self.text[self.i] != "[":
            raise ValueError("not a list")
        self.i += 1
        out, item, first = [], None, None
        while True:
            self._space()
            if self.i >= len(self.text):
                raise ValueError("unclosed list")
            if self.text[self.i] == ",":
                self.i += 1
                continue
            if self.text[self.i] == "]":
                self.i += 1
                return out
            key = self._string()
            self._space()
            if self.text[self.i] != ":":
                raise ValueError("expected a colon")
            self.i += 1
            value = self._value()
            if first is None:
                first = key
            if item is None or key == first or key in item:
                item = {}
                out.append(item)
            item[key] = value


def find_coords_layout(prompt: str) -> tuple[list | None, tuple | None]:
    """The coordinates list in the prompt (the last one) and its (start, end) span; (None, None) when absent."""
    starts = [m.start() for m in _LIST_START.finditer(prompt)]
    if not starts:
        return None, None
    start = starts[-1]
    end = _scan_to_close(prompt, start, "[", "]")
    items = None
    if end is not None:
        try:
            items = json.loads(prompt[start:end])
        except ValueError:
            items = None
    if items is None:
        try:
            reader = _StrippedReader(prompt, start)
            items = reader.items()
            end = reader.i
        except (ValueError, IndexError):
            return None, None
    if not isinstance(items, list) or not all(isinstance(i, dict) and "id" in i for i in items) or not items:
        return None, None
    return items, (start, end)


def find_vgl(prompt: str) -> tuple[dict | None, str]:
    """A VGL document as the prompt (a JSON object with VGL keys) and the text after it."""
    text = prompt.lstrip()
    if not text.startswith("{"):
        return None, prompt
    end = _scan_to_close(text, 0, "{", "}")
    if end is None:
        return None, prompt
    try:
        doc = json.loads(text[:end])
    except ValueError:
        return None, prompt
    if not isinstance(doc, dict) or not VGL_KEYS & set(doc):
        return None, prompt
    return doc, text[end:].strip()


def remove_span(prompt: str, span: tuple) -> str:
    return (prompt[: span[0]].rstrip() + " " + prompt[span[1]:].lstrip()).strip()


# ---- building the fields ----

def _fractions(bbox) -> dict:
    top, left, bottom, right = (max(0.0, min(1000.0, float(v))) / 1000 for v in bbox)
    return {"x_min": min(left, right), "y_min": min(top, bottom), "x_max": max(left, right), "y_max": max(top, bottom)}


def _ref_index(item: dict) -> int | None:
    source = str(item.get("from", "target"))
    if source == "target" or "bbox" in item:
        return None
    m = re.fullmatch(r"ref_image_(\d+)", source)
    return int(m.group(1)) if m else 0


def to_bounding_boxes(items: list, edit: bool) -> tuple[list, list]:
    """fal's bounding_boxes from Regional Boxes items; edits (from a reference) only for edit models."""
    boxes, dropped = [], []
    for item in items:
        label = str(item.get("id", "")).strip() or f"obj_{len(boxes) + 1}"
        description = str(item.get("desc", "")).strip() or label
        ref = _ref_index(item)
        target = item.get("bbox") if "bbox" in item else item.get("tgt_bbox")
        if ref is None:
            if not target:
                dropped.append(label)
                continue
            boxes.append({"label": label, "description": description, "box": _fractions(target)})
            continue
        source = item.get("src_bbox")
        if not edit or not source:
            dropped.append(label)
            continue
        box = {"label": label, "description": description, "source_image_index": ref, "source_box": _fractions(source)}
        if target:
            box["target_box"] = _fractions(target)
        boxes.append(box)
    return boxes, dropped


def to_regions(items: list) -> tuple[list, list]:
    """Krea's regions (boxes on the reference pictures) from the Regional Boxes items that start on a reference."""
    regions, dropped = [], []
    for item in items:
        label = str(item.get("id", "")).strip()
        ref, source = _ref_index(item), item.get("src_bbox")
        if ref is None or not source:
            dropped.append(label or "?")
            continue
        f = _fractions(source)
        region = {"image_idx": ref, "x": f["x_min"], "y": f["y_min"], "width": f["x_max"] - f["x_min"],
                  "height": f["y_max"] - f["y_min"], "note": str(item.get("desc", "")).strip()}
        if label:
            region["label"] = label
        regions.append(region)
    return regions, dropped


def apply_layout(model: dict, prompt: str) -> LayoutResult:
    """Move a layout from the prompt to the model's own layout field, when it has one."""
    by = inputs_by_name(model)
    out = LayoutResult(prompt=prompt)

    vgl_field = "vgl" if "vgl" in by else ("structured_prompt" if "structured_prompt" in by else None)
    if vgl_field:
        doc, rest = find_vgl(prompt)
        if doc is not None:
            out.args[vgl_field] = doc
            out.prompt = rest
            if not rest and by.get("prompt", {}).get("required"):
                out.prompt = str(doc.get("short_description", "")).strip()
            out.uses.append(("VGL in the prompt", vgl_field))
            return out

    layout_field = "bounding_boxes" if "bounding_boxes" in by else ("regions" if "regions" in by else None)
    if layout_field:
        items, span = find_coords_layout(prompt)
        if items:
            if layout_field == "bounding_boxes":
                built, out.dropped = to_bounding_boxes(items, edit=model.get("category") == "image-to-image")
            else:
                built, out.dropped = to_regions(items)
            if built:
                out.args[layout_field] = built
                out.prompt = remove_span(prompt, span)
                count = f"{len(built)} box" + ("es" if len(built) != 1 else "")
                out.uses.append(("Regional Boxes layout", f"{layout_field} ({count})"))
    return out


def layout_format(model: dict | None) -> str:
    """The Regional Boxes format whose layout this model takes from the prompt: "moss" (VGL), "ideogram"
    (structured caption), "coords" (bounding boxes or regions), or "" when it takes none. Published to the page so
    Regional Boxes' Auto follows the model's fields, whatever the provider."""
    by = inputs_by_name(model or {})
    if "vgl" in by:
        return "moss"
    if "structured_prompt" in by:
        return "ideogram"
    if "bounding_boxes" in by or "regions" in by:
        return "coords"
    return ""
