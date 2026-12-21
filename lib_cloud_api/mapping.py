"""Turn Forge's own controls and the model's schema into the arguments of one API call.

Three layers, as in the design:
1. map_native(): Forge's controls (prompt, size, seed, batch, steps, CFG, img2img images, mask, denoising) mapped
   onto the model's fields, plus the list of Forge controls the model ignores.
2. plan_slots(): whatever the model still asks for, assigned to a fixed pool of interface slots. What does not fit,
   and JSON fields, go to the Advanced JSON box.
3. Technical fields (safety checker, output format...) left to Settings.

Everything here is pure: no Gradio, no Forge, no network, so it is tested on its own.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

from .pricing import resolution_px

SLOT_LIMITS = {"dropdown": 6, "toggle": 6, "number": 6, "text": 3, "picture": 3}

# Fields Forge's own controls fill
NATIVE_FIELDS = frozenset({
    "prompt", "negative_prompt", "seed", "num_images", "image_size", "aspect_ratio", "resolution", "width", "height",
    "num_inference_steps", "guidance_scale", "strength",
    "image_url", "image_urls", "mask_url", "mask_image_url", "reference_image_url", "reference_image_urls",
})
# Fields set once in Settings, never in the accordion
SETTINGS_FIELDS = frozenset({
    "enable_safety_checker", "output_format", "output_compression", "safety_tolerance", "limit_generations",
    "sync_mode",
})
JSON_TYPES = frozenset({"json", "object", "array"})
MAIN_IMAGE_FIELDS = ("image_url", "image_urls")
REFERENCE_FIELDS = ("reference_image_urls", "reference_image_url")
MASK_FIELDS = ("mask_url", "mask_image_url")

PRESET_RATIOS = {"square_hd": 1.0, "square": 1.0, "portrait_4_3": 3 / 4, "portrait_16_9": 9 / 16,
                 "landscape_4_3": 4 / 3, "landscape_16_9": 16 / 9}

TAB_CATEGORY = {"txt2img": "text-to-image", "img2img": "image-to-image"}


@dataclass
class ForgeInputs:
    """What Forge's controls hold when Generate is pressed. The seed is already fixed (never -1)."""
    tab: str = "txt2img"
    prompt: str = ""
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    seed: int = 0
    batch_size: int = 1
    steps: int = 20
    cfg_scale: float = 1.0
    denoising_strength: float = 0.75
    init_images: int = 0      # img2img picture (0 or 1)
    extra_images: int = 0     # pictures in the ImageStitch gallery
    has_mask: bool = False    # inpaint mask present


@dataclass
class NativeMapping:
    args: dict = field(default_factory=dict)          # values to send, images excluded
    media: dict = field(default_factory=dict)         # field -> sources in order: "init", "extra", "mask"
    uses: list = field(default_factory=list)          # (forge control, what it becomes)
    ignored: list = field(default_factory=list)       # Forge controls the model does not accept
    per_call: int = 1                                 # images asked per request
    calls: int = 1                                    # requests for one Generate
    missing: list = field(default_factory=list)       # required fields nothing fills (model unusable here)


@dataclass
class Slot:
    name: str
    kind: str            # dropdown | toggle | number | text
    widget: str          # dropdown | checkbox | slider | number | textbox
    label: str
    info: str = ""
    choices: list = field(default_factory=list)
    default: object = None
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    required: bool = False
    is_list: bool = False
    typed: dict = field(default_factory=dict)   # dropdown text -> the model's own value (5 for "5")
    always: bool = False                         # sent even when it equals the default


# sent even at their default: the provider's own default may differ from the one shown (a clip's length sets its
# price, and the estimate counts the length on screen)
ALWAYS_SENT = frozenset({"duration"})


@dataclass
class SlotPlan:
    slots: list = field(default_factory=list)
    json_fields: list = field(default_factory=list)       # JSON fields and slot overflow
    settings_fields: list = field(default_factory=list)
    unsupported_media: list = field(default_factory=list)


DEFAULT_CHOICE = "(model default)"


def inputs_by_name(model: dict) -> dict:
    return {i["name"]: i for i in model.get("inputs", [])}


def pretty(name: str) -> str:
    text = name.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def _clamp(value, inp: dict):
    lo, hi = inp.get("min"), inp.get("max")
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return int(value) if inp.get("type") == "integer" else value


def nearest_ratio(choices, ratio: float) -> str | None:
    best, best_d = None, math.inf
    for choice in choices:
        parts = str(choice).split(":")
        if len(parts) != 2:
            continue
        try:
            value = float(parts[0]) / float(parts[1])
        except (ValueError, ZeroDivisionError):
            continue
        d = abs(math.log(value) - math.log(ratio))
        if d < best_d:
            best, best_d = choice, d
    return best


def nearest_preset(choices, ratio: float) -> str | None:
    best, best_d = None, math.inf
    for choice in choices:
        if choice not in PRESET_RATIOS:
            continue
        d = abs(math.log(PRESET_RATIOS[choice]) - math.log(ratio))
        if d < best_d or (d == best_d and choice == "square_hd"):
            best, best_d = choice, d
    return best


def _size_choice(choice) -> tuple[int, int] | None:
    parts = str(choice).lower().replace("*", "x").split("x")
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def nearest_size(choices, width: int, height: int) -> str | None:
    """The 'WxH' (or 'W*H') choice closest in shape, then in area, to width x height."""
    best, best_d = None, (math.inf, math.inf)
    for choice in choices:
        size = _size_choice(choice)
        if not size or min(size) <= 0:
            continue
        d = (round(abs(math.log(size[0] / size[1]) - math.log(width / height)), 3),
             abs(math.log(size[0] * size[1]) - math.log(width * height)))
        if d < best_d:
            best, best_d = choice, d
    return best


def resolution_choice(choices, long_side: int, short_side: int | None = None) -> str | None:
    """The smallest resolution label that covers the size, else the largest one. Video labels ("720p") name the
    short side; the others ("2K") the long side."""
    def need(choice):
        return short_side if short_side and re.fullmatch(r"\s*\d{3,4}p\s*", str(choice), re.I) else long_side

    priced = sorted((px, c) for c in choices if (px := resolution_px(c)))
    for px, choice in priced:
        if px >= need(choice):
            return choice
    return priced[-1][1] if priced else None


INT32_MAX = 2**31 - 1


def fit_seed(model: dict, seed) -> int:
    """Forge's seed (up to 2**32 - 1) folded into the range the model takes: its own min/max when the catalog has
    them, else 0..2**31 - 1, the signed 32-bit integer many APIs use (Google rejects anything above it). The
    infotext records the folded seed, so the picture can still be made again."""
    spec = inputs_by_name(model).get("seed") or {}
    low = spec.get("min") if isinstance(spec.get("min"), (int, float)) and spec["min"] >= 0 else 0
    high = spec.get("max") if isinstance(spec.get("max"), (int, float)) and spec["max"] > low else INT32_MAX
    low, high, seed = int(low), int(high), int(seed)
    return seed if low <= seed <= high else low + (seed - low) % (high - low + 1)


def map_native(model: dict, f: ForgeInputs) -> NativeMapping:
    by = inputs_by_name(model)
    out = NativeMapping()
    args, uses = out.args, out.uses

    if "prompt" in by:
        args["prompt"] = f.prompt
        uses.append(("Prompt", "prompt"))
    if "negative_prompt" in by:
        args["negative_prompt"] = f.negative_prompt
        uses.append(("Negative prompt", "negative_prompt"))
    if "seed" in by:
        args["seed"] = fit_seed(model, f.seed)
        uses.append(("Seed", "seed"))

    size = []
    if "width" in by and "height" in by:
        args["width"], args["height"] = _clamp(f.width, by["width"]), _clamp(f.height, by["height"])
        size.append(f"width/height {args['width']}×{args['height']}")
    if "image_size" in by:
        inp = by["image_size"]
        choices = inp.get("enum") or []
        if inp.get("has_custom_size") or not choices:
            args["image_size"] = {"width": f.width, "height": f.height}
            size.append(f"image_size {f.width}×{f.height} (exact)")
        elif (preset := nearest_preset(choices, f.width / f.height) or nearest_size(choices, f.width, f.height)):
            args["image_size"] = preset
            size.append(f"image_size {preset}")
    if "aspect_ratio" in by and by["aspect_ratio"].get("enum"):
        ratio = nearest_ratio([c for c in by["aspect_ratio"]["enum"] if c != "auto"], f.width / f.height)
        if ratio:
            args["aspect_ratio"] = ratio
            size.append(f"aspect_ratio {ratio}")
    if "resolution" in by and by["resolution"].get("enum"):
        res = resolution_choice(by["resolution"]["enum"], max(f.width, f.height), min(f.width, f.height))
        if res:
            args["resolution"] = res
            size.append(f"resolution {res}")
    if size:
        uses.append(("Width × Height", " + ".join(size)))

    batch = max(1, int(f.batch_size))
    if "num_images" in by:
        top = int(by["num_images"].get("max") or 1)
        out.per_call = min(batch, max(1, top))
        out.calls = math.ceil(batch / out.per_call)
        args["num_images"] = out.per_call
        uses.append(("Batch size", "num_images" if out.calls == 1 else f"num_images {out.per_call} × {out.calls} calls"))
    else:
        out.per_call, out.calls = 1, batch
        uses.append(("Batch size", "1 call" if batch == 1 else f"{batch} calls in sequence"))

    if "num_inference_steps" in by:
        args["num_inference_steps"] = _clamp(int(f.steps), by["num_inference_steps"])
        uses.append(("Sampling steps", "num_inference_steps"))
    if "guidance_scale" in by:
        args["guidance_scale"] = _clamp(float(f.cfg_scale), by["guidance_scale"])
        uses.append(("CFG Scale", "guidance_scale"))

    if f.tab == "img2img":
        if "strength" in by:
            args["strength"] = _clamp(float(f.denoising_strength), by["strength"])
            uses.append(("Denoising strength", "strength"))

    available = {"init": f.tab == "img2img" and f.init_images > 0, "extra": f.extra_images > 0,
                 "mask": f.tab == "img2img" and f.has_mask}
    names = {"init": "img2img image", "extra": "ImageStitch", "mask": "Inpaint mask"}
    for name, sources in assign_pictures(model, f.tab).items():
        sources = [src for src in sources if available[src]]
        if sources:
            out.media[name] = sources
            uses.append((" + ".join(names[src] for src in sources), name))

    out.ignored = ["Sampling method", "Schedule type"]
    if "num_inference_steps" not in by:
        out.ignored.append("Sampling steps")
    if "guidance_scale" not in by:
        out.ignored.append("CFG Scale")
    if "negative_prompt" not in by:
        out.ignored.append("Negative prompt")
    if f.tab == "img2img" and "strength" not in by:
        out.ignored.append("Denoising strength")

    picture_slots = {s.name for s in plan_slots(model, f.tab).slots if s.kind == "picture"}
    for name, inp in by.items():
        if not inp.get("required") or name in args or name in out.media or name in picture_slots:
            continue
        if inp.get("media_kind") or name in NATIVE_FIELDS:
            out.missing.append(name)
    return out


def _is_image(inp: dict) -> bool:
    return inp.get("media_kind") == "image"


def assign_pictures(model: dict, tab: str) -> dict:
    """Which picture fields Forge's own pictures fill: field -> sources ("init", "extra", "mask"), in order.

    The img2img picture goes to the model's main image field; failing that to its reference field; failing that to
    its first picture field (the person in a try-on). The ImageStitch gallery goes to the reference list, or to the
    image list (after the img2img picture). In txt2img only the gallery exists.
    """
    by = inputs_by_name(model)
    out: dict = {}
    init_field = None
    if tab == "img2img":
        init_field = next((n for n in (*MAIN_IMAGE_FIELDS, *REFERENCE_FIELDS) if n in by), None)
        if init_field is None:
            pictures = [i for i in model.get("inputs", []) if _is_image(i) and i["name"] not in MASK_FIELDS]
            first = next((i for i in pictures if i.get("required")), pictures[0] if pictures else None)
            init_field = first["name"] if first else None
        if init_field:
            out[init_field] = ["init"]
    for name in ("reference_image_urls", "image_urls", "reference_image_url"):
        if name not in by or (name == init_field and not by[name].get("is_list")):
            continue
        out.setdefault(name, []).append("extra")  # after the img2img picture when it is the same list
        break
    if tab == "img2img":
        mask = next((n for n in MASK_FIELDS if n in by), None)
        if mask:
            out[mask] = ["mask"]
    return out


def usable_in(model: dict, tab: str) -> bool:
    """Whether the model can run from this tab: every required field it has can be filled there.

    Text-to-image models that need a picture (inpainting, control images) are offered in img2img instead.
    """
    category = model.get("category")
    probe = ForgeInputs(tab=tab, init_images=1, extra_images=1, has_mask=True)
    if "tabs" in model:  # catalogs that say where each model works (one model that both makes and edits)
        return tab in model["tabs"] and not map_native(model, probe).missing
    if category in ("text-to-video", "image-to-video"):  # catalogs without "tabs" (fal)
        wanted = "text-to-video" if tab == "txt2img" else "image-to-video"
        return category == wanted and not map_native(model, probe).missing
    if tab == "txt2img":
        return category == "text-to-image" and not map_native(model, probe).missing
    if category == "image-to-image":
        return not map_native(model, probe).missing
    return category == "text-to-image" and not usable_in(model, "txt2img") and not map_native(model, probe).missing


def plan_slots(model: dict, tab: str = "img2img", limits: dict | None = None) -> SlotPlan:
    limits = limits or SLOT_LIMITS
    used = dict.fromkeys(limits, 0)
    plan = SlotPlan()
    native_pictures = assign_pictures(model, tab)
    for inp in model.get("inputs", []):
        name, typ = inp["name"], inp.get("type")
        if name in NATIVE_FIELDS or name in native_pictures:
            continue
        if name in SETTINGS_FIELDS:
            plan.settings_fields.append(name)
            continue
        if _is_image(inp):
            if used["picture"] < limits["picture"]:
                used["picture"] += 1
                plan.slots.append(Slot(name=name, kind="picture", widget="image", label=pretty(name),
                                       info=inp.get("description", ""), required=bool(inp.get("required")),
                                       is_list=bool(inp.get("is_list"))))
            else:
                plan.unsupported_media.append(name)
            continue
        if inp.get("media_kind"):
            plan.unsupported_media.append(name)
            continue
        if typ in JSON_TYPES or (typ == "enum" and inp.get("is_list")):
            plan.json_fields.append(name)
            continue
        slot = _slot_for(inp)
        if used[slot.kind] >= limits[slot.kind]:
            plan.json_fields.append(name)
            continue
        used[slot.kind] += 1
        plan.slots.append(slot)
    return plan


def _slot_for(inp: dict) -> Slot:
    name, typ, default = inp["name"], inp.get("type"), inp.get("default")
    base = {"name": name, "label": inp.get("label") or pretty(name), "info": inp.get("description", "")}
    if typ == "boolean":
        return Slot(kind="toggle", widget="checkbox", default=bool(default), **base)
    if typ == "enum":
        raw = list(inp.get("enum") or [])
        choices = [str(c) for c in raw]
        typed = {str(c): c for c in raw if not isinstance(c, str)}
        if default is None or str(default) not in choices:
            choices = [DEFAULT_CHOICE, *choices]
            default = DEFAULT_CHOICE
        return Slot(kind="dropdown", widget="dropdown", choices=choices, default=str(default), typed=typed,
                    always=name in ALWAYS_SENT and default != DEFAULT_CHOICE, **base)
    if typ in ("integer", "number"):
        lo, hi = inp.get("min"), inp.get("max")
        ranged = isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo < hi
        if ranged and default is not None and hi - lo <= 1000:
            step = 1 if typ == "integer" else (0.01 if hi - lo <= 2 else 0.1)
            return Slot(kind="number", widget="slider", default=default, minimum=float(lo), maximum=float(hi),
                        step=step, **base)
        return Slot(kind="number", widget="number", default=default, minimum=lo if ranged else None,
                    maximum=hi if ranged else None, step=1 if typ == "integer" else None, **base)
    return Slot(kind="text", widget="textbox", default=default if isinstance(default, str) else "", **base)


def slot_args(plan: SlotPlan, values: dict) -> dict:
    """Arguments from slot values: only what differs from the model default, never the default sentinel.

    Picture slots are left out: their pictures are encoded by the caller, which knows how to send them.
    """
    out = {}
    for slot in plan.slots:
        if slot.kind == "picture" or slot.name not in values:
            continue
        value = values[slot.name]
        if value is None or value == "" or value == DEFAULT_CHOICE:
            continue
        if slot.kind == "number":
            value = int(value) if slot.step == 1 else float(value)
        if slot.default is not None and value == slot.default and not slot.always:
            continue
        out[slot.name] = slot.typed.get(value, value) if isinstance(value, str) else value
    return out


def parse_json_override(text: str) -> dict:
    """The Advanced JSON box: empty, or one JSON object. Raises ValueError with a message for the person."""
    text = (text or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Advanced JSON is not valid JSON: {e.msg} (line {e.lineno}, column {e.colno})") from None
    if not isinstance(value, dict):
        raise ValueError("Advanced JSON must be one object, like {\"key\": value}")
    return value


def effective_args(model: dict, args: dict) -> dict:
    """Model defaults overlaid with what will be sent: what the model will actually run with (for pricing)."""
    out = {i["name"]: i["default"] for i in model.get("inputs", []) if i.get("default") is not None}
    out.update(args)
    return out
