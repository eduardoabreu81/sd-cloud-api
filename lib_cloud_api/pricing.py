"""Price estimates from the free-text pricing notes in the fal catalog.

fal describes prices in prose ("$0.08 per image", "$0.03 at 1K, $0.06 at 2K", "The first processed megapixel
will cost $0.07..."). parse_pricing() turns the forms it recognises into a small dict and returns None for the
rest (token-based prices, compute seconds, no note at all). estimate() then prices one run. An estimate is a
guide for the confirmation step, never a bill: add-ons such as web search are not counted.
"""

from __future__ import annotations

import math
import re

_NUM = r"(\d+(?:\.\d+)?)"

# resolution labels in pricing notes and enums, as the long side in pixels
_RES_PX = {"0.5K": 512, "768": 768, "1K": 1024, "1.5K": 1536, "2K": 2048, "2.5K": 2560, "3K": 3072, "3.5K": 3584,
           "4K": 4096, "8K": 8192}


def resolution_px(label: str) -> int | None:
    """Long side in pixels for a resolution label: '1K', '1.5K', '768 x 768', '1080p', '512'."""
    text = str(label).strip().upper().replace(" ", "")
    if re.fullmatch(r"\d{3,5}", text):
        return int(text)
    match = re.fullmatch(r"(\d+(?:\.\d+)?)K", text)
    if match:
        return int(round(float(match.group(1)) * 1024))
    match = re.fullmatch(r"(\d+)[X×](\d+)", text)
    if match:
        return max(int(match.group(1)), int(match.group(2)))
    match = re.fullmatch(r"(\d+)P", text)
    if match:
        return int(match.group(1))
    match = re.fullmatch(r"(\d+(?:\.\d+)?)MP", text)
    if match:
        return int(round(math.sqrt(float(match.group(1))) * 1024))
    return None


def _norm_res(label: str) -> str:
    px = resolution_px(label)
    for name, value in _RES_PX.items():
        if value == px:
            return name
    return str(label).strip()


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def _multipliers(text: str) -> dict[str, float]:
    """'2K and 4K outputs will be charged at 1.5 times and 2 times' -> {'2K': 1.5, '4K': 2.0}."""
    out: dict[str, float] = {}
    for sentence in _sentences(text):
        if "times" not in sentence or "charged" not in sentence:
            continue
        labels = re.findall(r"(\d+(?:\.\d+)?K)\b", sentence)
        factors = re.findall(_NUM + r"\s*times", sentence)
        if labels and len(labels) == len(factors):
            for label, factor in zip(labels, factors):
                out[_norm_res(label)] = float(factor)
    return out


_VIDEO_RES = re.compile(r"\b(\d{3,4}p|\d(?:\.\d)?k)\b", re.I)
_EXAMPLE = re.compile(r"for example|for \$\s*\d|\b(?:a|an|one)\s+\d+(?:\.\d+)?[- ]?(?:s|sec|second)s?\b|"
                      r"\b\d+(?:\.\d+)?[- ]?(?:s|sec|second)s?\s+(?:\d{3,4}p\s+)?(?:video|clip)", re.I)
_PER_SECOND = re.compile(r"/\s*s(?:ec(?:ond)?)?\b|per\s+second|each second|every second", re.I)


def parse_video_pricing(text: str | None) -> dict | None:
    """Per-second video prices from a note: {"kind": "per_second", "rates": [[tags, usd], ...]} with tags such as
    "720p", "audio", "no audio", or None when the note prices otherwise (per megapixel, per clip) or not at all.
    Example totals ("A 5-second video costs $0.25") are skipped. Each price takes the resolution named nearest to
    it in its sentence."""
    if not text:
        return None
    note = " ".join(str(text).split())
    if not _PER_SECOND.search(note) or re.search(r"megapixel|\bMP\b", note, re.I):
        return None
    rates = []
    for sentence in re.split(r"(?<=[.;])\s+", note):
        if _EXAMPLE.search(sentence):
            continue
        prices = list(re.finditer(r"\$\s*" + _NUM, sentence))
        labels = list(_VIDEO_RES.finditer(sentence))
        for k, match in enumerate(prices):
            limit = prices[k + 1].start() if k + 1 < len(prices) else len(sentence)
            # a resolution right after the price ("$0.05 per second at 480p") is its own unless a comma starts
            # another clause first ("$0.05, and at 720p ..."); otherwise the last one named before it
            after = next((lb for lb in labels if match.end() <= lb.start() < limit
                          and "," not in sentence[match.end():lb.start()]), None)
            before = [lb for lb in labels if lb.end() <= match.start()]
            label = after or (before[-1] if before else None)
            tags = [label.group(1).lower()] if label else []
            near = sentence[match.end():limit][:40].lower()
            if "without audio" in near or "no audio" in near or "audio off" in near:
                tags.append("no audio")
            elif re.search(r"\bwith\b(?!out)", near) or "audio on" in near:
                tags.append("audio")
            rates.append([tags, float(match.group(1))])
    if not rates:
        return None
    return {"kind": "per_second", "rates": rates}


def video_seconds(args: dict, model: dict | None = None) -> float | None:
    """The clip length a request asks for: duration as 5, "5", "8s" or "5.5"; else the model's default."""
    value = (args or {}).get("duration")
    if value is None and model:
        value = next((i.get("default") for i in model.get("inputs", []) if i.get("name") == "duration"), None)
    if value is None:
        return None
    match = re.match(r"\s*(\d+(?:\.\d+)?)", str(value))
    return float(match.group(1)) if match else None


def parse_pricing(text: str | None) -> dict | None:
    """Recognised pricing forms as a dict, or None when the note gives no usable rate."""
    if not text:
        return None
    note = " ".join(str(text).split())

    if re.search(r"\btokens?\b|per (?:compute )?second|\bstarted\b", note, re.I):
        return None  # token prices, compute time and "per started N megapixels" upscalers

    modes = re.findall(r"\$\s*" + _NUM + r"\s*per\s*(megapixel|image)\s*in\s*(\w+)\s*mode", note, re.I)
    if len(modes) >= 2:
        unit = "mp" if modes[0][1].lower() == "megapixel" else "image"
        return {"kind": "by_mode", "unit": unit, "usd": {m.lower(): float(v) for v, _, m in modes}}
    modes = re.findall(r"\$\s*" + _NUM + r"\s*(?:per (?:generated |output )?image\s*)?with\s*([A-Za-z][A-Za-z-]*(?: [A-Za-z][A-Za-z-]*)?)"
                       r"(?=\s*(?:quality)?\s*(?:,|\.|;|\band\b|\bor\b|$))", note, re.I)
    if len(modes) >= 2:
        usd = {re.sub(r"\s+quality$", "", m.strip(), flags=re.I).lower(): float(v) for v, m in modes}
        return {"kind": "by_mode", "unit": "image", "usd": usd}

    first = (re.search(r"first (?:processed )?megapixel will cost \$\s*" + _NUM + r".*?additional megapixel will cost \$\s*" + _NUM,
                       note, re.I)
             or re.search(r"\$\s*" + _NUM + r"\s*for the first megapixel generated, then \$\s*" + _NUM
                          + r"\s*for each subsequent megapixel", note, re.I))
    if first:
        return {"kind": "mp_first", "first": float(first.group(1)), "extra": float(first.group(2))}

    table = re.findall(r"\$\s*" + _NUM + r"\s*(?:per (?:generated |output )?image\s*)?at\s*(\d+(?:\.\d+)?K|\d+\s*[×x]\s*\d+)", note, re.I)
    if len(table) < 2:
        table = re.findall(r"\$\s*" + _NUM + r"\s*per\s*(\d+(?:\.\d+)?K)\s*image", note, re.I)
    if len(table) >= 2:
        return {"kind": "image_by_res", "usd": {_norm_res(res): float(v) for v, res in table}}

    per_call = re.search(r"\$\s*" + _NUM + r"\s*per\s*(?:request|generation)\b", note, re.I)
    if per_call:
        return {"kind": "call", "usd": float(per_call.group(1))}

    per_mp = re.search(r"\$\s*" + _NUM + r"\s*(?:per|/)\s*(?:megapixel|MP)\b", note, re.I)
    if per_mp:
        return {"kind": "mp", "usd": float(per_mp.group(1)), "mult": _multipliers(note)}

    per_image = (re.search(r"\$\s*" + _NUM + r"\s*(?:per|/)\s*(?:generated |output )?image", note, re.I)
                 or re.search(r"for 1 image your request will cost \$\s*" + _NUM, note, re.I)
                 or re.search(r"per (?:generated |output )?image at \$\s*" + _NUM, note, re.I)
                 or re.search(r"image costs? \$\s*" + _NUM, note, re.I))
    if per_image:
        return {"kind": "image", "usd": float(per_image.group(1)), "mult": _multipliers(note)}
    return None


def _pick_res(rates: dict[str, float], resolution: str | None, long_side: int) -> str | None:
    """The rate key for the requested resolution, or the smallest one that covers the long side."""
    if resolution:
        key = _norm_res(resolution)
        if key in rates:
            return key
    priced = sorted((resolution_px(k) or 0, k) for k in rates)
    for px, key in priced:
        if px >= long_side:
            return key
    return priced[-1][1] if priced else None


def estimate(price: dict | None, *, width: int, height: int, images: int, calls: int | None = None,
             args: dict | None = None) -> float | None:
    """USD for one run of `images` outputs in `calls` requests at width x height, or None.

    `args` are the effective values sent to the model, model defaults included, so a mode or resolution the
    person left at its default still prices right. When the mode cannot be told, the dearest one is used: an
    estimate errs high, since it only decides whether to ask before spending.
    """
    if not price or images < 1:
        return None
    calls = calls or images
    args = args or {}
    if price["kind"] == "per_second":
        return _per_second(price, args) * images if _per_second(price, args) is not None else None
    megapixels = width * height / 1e6
    resolution = args.get("resolution")
    long_side = max(width, height)
    kind = price["kind"]

    if kind == "mp_first":
        per = price["first"] + price["extra"] * max(0, math.ceil(megapixels - 1e-9) - 1)
        return per * images
    if kind == "by_mode":
        wanted = {str(v).strip().lower().replace("_", " ") for v in args.values() if isinstance(v, str)}
        rate = next((r for m, r in price["usd"].items() if m in wanted), max(price["usd"].values()))
        return rate * (megapixels if price["unit"] == "mp" else 1) * images
    if kind == "call":
        return price["usd"] * calls
    if kind == "by_tags":
        return _by_tags(price["usd"], args, resolution) * images
    if kind == "image_by_res":
        key = _pick_res(price["usd"], resolution, long_side)
        return price["usd"][key] * images if key else None

    mult = 1.0
    if price.get("mult"):
        key = _norm_res(resolution) if resolution else _pick_res({**price["mult"], "1K": 1.0}, None, long_side)
        mult = price["mult"].get(key, 1.0)
    if kind == "mp":
        return price["usd"] * megapixels * mult * images
    if kind == "image":
        return price["usd"] * mult * images
    return None


def _per_second(price: dict, args: dict) -> float | None:
    """USD for one clip: the rate for its resolution and audio choice, times its length. `args` carry the effective
    values, the duration (seconds) included under "duration"."""
    seconds = video_seconds(args)
    if not seconds:
        return None
    if "usd" in price:
        return price["usd"] * seconds
    rates = price.get("rates") or []
    if not rates:
        return None
    wanted = set()
    if args.get("resolution"):
        asked = str(args["resolution"]).strip().lower()
        listed = {t for tags, _ in rates for t in tags if _VIDEO_RES.fullmatch(t)}
        every_row_has_one = all(any(_VIDEO_RES.fullmatch(t) for t in tags) for tags, _ in rates)
        if asked not in listed and listed and every_row_has_one:  # the nearest listed one at or above it
            # (rows without a resolution are the base rate, which covers the unlisted ones)
            px = resolution_px(asked) or 0
            above = sorted((resolution_px(t) or 0, t) for t in listed if (resolution_px(t) or 0) >= px)
            asked = above[0][1] if above else max(listed, key=lambda t: resolution_px(t) or 0)
        wanted.add(asked)
    audio = args.get("generate_audio")
    if isinstance(audio, bool):
        wanted.add("audio" if audio else "no audio")
    return _by_tags(rates, {}, None, wanted) * seconds


def _by_tags(table: list, args: dict, resolution: str | None, wanted: set | None = None) -> float:
    """OpenRouter-style variant prices: [[tags, usd], ...] with tags like ["high", "2k"]. The most specific line
    whose tags all match the request wins; failing that, the lines matching the most tags, dearest first."""
    if wanted is None:
        wanted = {str(v).strip().lower() for v in args.values() if isinstance(v, str)}
        if resolution:
            wanted.add(_norm_res(resolution).lower())
    exact = [(len(tags), usd) for tags, usd in table if set(tags) <= wanted]
    if exact:
        top = max(n for n, _ in exact)
        return max(usd for n, usd in exact if n == top)
    scored = [(len(set(tags) & wanted), usd) for tags, usd in table]
    top = max(n for n, _ in scored)
    return max(usd for n, usd in scored if n == top)


def describe_price(price: dict | None) -> str:
    """A short text for a structured price, used where the model has no pricing note of its own."""
    if not price:
        return ""
    if price.get("kind") == "per_second":
        if "usd" in price:
            return f"{money(price['usd'])} per second of video"
        parts = []
        for tags, usd in price.get("rates") or []:
            parts.append(f"{money(usd)}/s" + (f" ({', '.join(tags)})" if tags else ""))
        return "per second of video: " + ", ".join(parts[:6])
    return ""


def money(usd: float) -> str:
    return f"${usd:.3f}" if usd < 0.1 else f"${usd:.2f}"
