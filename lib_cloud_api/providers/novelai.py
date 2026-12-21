"""NovelAI: its anime and furry image models (NAI Diffusion V3 to V5), through image.novelai.net.

Based on Metachs' sdwebui-nai-api (https://github.com/Metachs/sdwebui-nai-api, zlib license): the request layout, the
model list, the negative and quality presets and the A1111-to-NovelAI weight conversion come from it, updated to the
current API (checked 21-12-2026 against https://image.novelai.net/docs/openapi.json; api.novelai.net is retired).

POST /ai/generate-image {input, model, action, parameters} answers with a ZIP of PNGs. GET /user/subscription gives
the Opus status, the Anlas balance and the V5 allowance. The API publishes no prices: Opus generates for free up to a
1024x1024 area, 28 steps and one picture (V5 uses up a monthly allowance); beyond that NovelAI charges Anlas.

NovelAI's terms ask for every generation to be started by a person: no loops, scripts or batch jobs. So a Generate
makes one request (up to 4 pictures in it, as on the site) and Batch count above 1 is refused.
"""

from __future__ import annotations

import io
import math
import re
import zipfile

from .. import http
from ..errors import CloudError
from .base import Provider, Result

API = "https://image.novelai.net"
LABEL = "NovelAI"
FREE_AREA = 1024 * 1024
FREE_STEPS = 28
MAX_AREA = 1792 * 1728
HINTS = {401: "NovelAI rejected the key (401): {detail} Check the persistent API token in Settings → Cloud API.",
         402: "NovelAI: not enough Anlas for this request (402). {detail}",
         403: "NovelAI refused the request (403): {detail}",
         429: "NovelAI is busy with another request from this account (429). Try again in a moment. {detail}"}
TRIAL = ("NovelAI's free trial works only on novelai.net, where it asks for a captcha. Through the API, NovelAI needs "
         "an Opus subscription or Anlas.")

# negative presets (Metachs, from NovelAI's site)
V3_UC = ("lowres, {bad}, error, fewer, extra, missing, worst quality, jpeg artifacts, bad quality, watermark, "
         "unfinished, displeasing, chromatic aberration, signature, extra digits, artistic error, username, scan, "
         "[abstract]")
V3_UC_LIGHT = "lowres, jpeg artifacts, worst quality, watermark, blurry, very displeasing"
V3_UC_HUMAN = V3_UC + ", bad anatomy, bad hands, @_@, mismatched pupils, heart-shaped pupils, glowing eyes"
V3F_UC = ("{{worst quality}}, [displeasing], {unusual pupils}, guide lines, {{unfinished}}, {bad}, url, artist name, "
          "{{tall image}}, mosaic, {sketch page}, comic panel, impact (font), [dated], {logo}, ych, {what}, "
          "{where is your god now}, {distorted text}, repeated text, {floating head}, {1994}, {widescreen}, "
          "absolutely everyone, sequence, {compression artifacts}, hard translated, {cropped}, {commissioner name}, "
          "unknown text, high contrast")
V3F_UC_LIGHT = ("{worst quality}, guide lines, unfinished, bad, url, tall image, widescreen, compression artifacts, "
                "unknown text")
V4_UC = ("blurry, lowres, error, film grain, scan artifacts, worst quality, bad quality, jpeg artifacts, very "
         "displeasing, chromatic aberration, multiple views, logo, too many watermarks, white blank page, blank page")
V4_UC_LIGHT = ("blurry, lowres, error, worst quality, bad quality, jpeg artifacts, very displeasing, white blank "
               "page, blank page")
V4C_UC = ("blurry, lowres, error, film grain, scan artifacts, worst quality, bad quality, jpeg artifacts, very "
          "displeasing, chromatic aberration, logo, dated, signature, multiple views, gigantic breasts, white blank "
          "page, blank page")
V4C_UC_LIGHT = ("blurry, lowres, error, worst quality, bad quality, jpeg artifacts, very displeasing, logo, dated, "
                "signature, white blank page, blank page")
V45_UC = ("lowres, artistic error, film grain, scan artifacts, worst quality, bad quality, jpeg artifacts, very "
          "displeasing, chromatic aberration, dithering, halftone, screentone, multiple views, logo, too many "
          "watermarks, negative space, blank page")
V45_UC_LIGHT = ("lowres, artistic error, scan artifacts, worst quality, bad quality, jpeg artifacts, multiple views, "
                "very displeasing, too many watermarks, negative space, blank page")
V45_UC_FURRY = ("{worst quality}, distracting watermark, unfinished, bad quality, {widescreen}, upscale, {sequence}, "
                "{{grandfathered content}}, blurred foreground, chromatic aberration, sketch, everyone, [sketch "
                "background], simple, [flat colors], ych (character), outline, multiple scenes, [[horror (theme)]], "
                "comic")
V45_UC_HUMAN = V45_UC + ", @_@, mismatched pupils, glowing eyes, bad anatomy"
V45C_UC = ("blurry, lowres, upscaled, artistic error, film grain, scan artifacts, worst quality, bad quality, jpeg "
           "artifacts, very displeasing, chromatic aberration, halftone, multiple views, logo, too many watermarks, "
           "negative space, blank page")
V45C_UC_LIGHT = ("blurry, lowres, upscaled, artistic error, scan artifacts, jpeg artifacts, logo, too many watermarks, "
                 "negative space, blank page")
V45C_UC_HUMAN = ("blurry, lowres, upscaled, artistic error, film grain, scan artifacts, bad anatomy, bad hands, worst "
                 "quality, bad quality, jpeg artifacts, very displeasing, chromatic aberration, halftone, multiple "
                 "views, logo, too many watermarks, @_@, mismatched pupils, glowing eyes, negative space, blank page")
V5_UC_LIGHT = ("lowres, bad hands, bad anatomy, artistic error, sepia, white haze, worst quality, very displeasing, "
               "jpeg artifacts, 0::ai-generated::")

# id -> what the request needs. version: 3, 4, 45 or 5; uc: (label, tags) in NovelAI's ucPreset order
MODELS = {
    "nai-diffusion-5-full": {"title": "NAI Diffusion V5 Full", "version": 5, "featured": True,
                             "quality": "very aesthetic, masterpiece, no text",
                             "uc": [("Heavy", V45_UC), ("Light", V5_UC_LIGHT), ("Furry focus", V45_UC_FURRY),
                                    ("Human focus", V45_UC_HUMAN)]},
    "nai-diffusion-5-curated": {"title": "NAI Diffusion V5 Curated", "version": 5, "featured": True,
                                "quality": "masterpiece, no text, -0.8::feet::, rating:general",
                                "uc": [("Heavy", V45C_UC), ("Light", V45C_UC_LIGHT), ("Human focus", V45C_UC_HUMAN)]},
    "nai-diffusion-5-full-medium": {"title": "NAI Diffusion V5 Medium", "version": 5, "medium": True,
                                    "quality": "very aesthetic, masterpiece, no text", "uc": []},
    "nai-diffusion-4-5-full": {"title": "NAI Diffusion V4.5 Full", "version": 45, "featured": True,
                               "quality": "very aesthetic, masterpiece, no text",
                               "uc": [("Heavy", V45_UC), ("Light", V45_UC_LIGHT), ("Furry focus", V45_UC_FURRY),
                                      ("Human focus", V45_UC_HUMAN)]},
    "nai-diffusion-4-5-curated": {"title": "NAI Diffusion V4.5 Curated", "version": 45,
                                  "quality": "masterpiece, no text, -0.8::feet::, rating:general",
                                  "uc": [("Heavy", V45C_UC), ("Light", V45C_UC_LIGHT),
                                         ("Human focus", V45C_UC_HUMAN)]},
    "nai-diffusion-4-full": {"title": "NAI Diffusion V4 Full", "version": 4,
                             "quality": "no text, best quality, very aesthetic, absurdres",
                             "uc": [("Heavy", V4_UC), ("Light", V4_UC_LIGHT)]},
    "nai-diffusion-4-curated-preview": {"title": "NAI Diffusion V4 Curated", "version": 4,
                                        "quality": "rating:general, best quality, very aesthetic, absurdres",
                                        "uc": [("Heavy", V4C_UC), ("Light", V4C_UC_LIGHT)]},
    "nai-diffusion-3": {"title": "NAI Diffusion Anime V3", "version": 3,
                        "quality": "best quality, amazing quality, very aesthetic, absurdres",
                        "uc": [("Heavy", V3_UC), ("Light", V3_UC_LIGHT), ("Human focus", V3_UC_HUMAN)]},
    "nai-diffusion-furry-3": {"title": "NAI Diffusion Furry V3", "version": 3,
                              "quality": "{best quality}, {amazing quality}",
                              "uc": [("Heavy", V3F_UC), ("Light", V3F_UC_LIGHT)]},
}
NO_PRESET = "None"

# Forge's sampler and schedule names -> NovelAI's
SAMPLERS = {"euler": "k_euler", "euler a": "k_euler_ancestral", "dpm++ 2s a": "k_dpmpp_2s_ancestral",
            "dpm++ 2m": "k_dpmpp_2m", "dpm++ sde": "k_dpmpp_sde", "dpm++ 2m sde": "k_dpmpp_2m_sde", "ddim": "ddim"}
SCHEDULES = {"karras": "karras", "exponential": "exponential", "polyexponential": "polyexponential"}


def sampler_for(name: str | None) -> str | None:
    return SAMPLERS.get(str(name or "").strip().lower())


def schedule_for(name: str | None) -> str | None:
    return SCHEDULES.get(str(name or "").strip().lower())


# ---- the catalog ----

def catalog_models() -> list[dict]:
    out = []
    for model_id, spec in MODELS.items():
        medium = spec.get("medium")
        inputs = [
            {"name": "prompt", "type": "string", "required": True, "multiline": True},
            {"name": "width", "type": "integer", "min": 64, "max": 2048, "default": 832},
            {"name": "height", "type": "integer", "min": 64, "max": 2048, "default": 1216},
            {"name": "seed", "type": "integer", "min": 0, "max": 4294967295},
            {"name": "num_images", "type": "integer", "min": 1, "max": 4, "default": 1},
            {"name": "strength", "type": "number", "min": 0.01, "max": 0.99, "default": 0.7},
            {"name": "image_url", "type": "string", "media_kind": "image"},
            {"name": "mask_url", "type": "string", "media_kind": "image"},
            {"name": "quality_tags", "type": "boolean", "default": True, "label": "Quality tags",
             "description": "Add NovelAI's quality tags to the prompt"},
            {"name": "variety_boost", "type": "boolean", "default": False, "label": "Variety Boost",
             "description": "More varied compositions (skips guidance early on)"},
        ]
        if not medium:   # the medium model runs 14 steps with no negative prompt, as on the site
            inputs[1:1] = [{"name": "negative_prompt", "type": "string"}]
            inputs += [
                {"name": "num_inference_steps", "type": "integer", "min": 1, "max": 50, "default": 28},
                {"name": "guidance_scale", "type": "number", "min": 0.0, "max": 10.0, "default": 5.0},
                {"name": "uc_preset", "type": "enum", "label": "Negative preset", "enum": [label for label, _ in spec["uc"]] + [NO_PRESET],
                 "default": spec["uc"][0][0] if spec["uc"] else NO_PRESET,
                 "description": "Negative tags NovelAI adds before yours"},
                {"name": "cfg_rescale", "type": "number", "min": 0.0, "max": 1.0, "default": 0.0, "label": "CFG rescale",
                 "description": "Tones down the colors high CFG brings"},
            ]
        inputs.append({"name": "noise", "type": "number", "min": 0.0, "max": 0.99, "default": 0.0,
                       "description": "img2img: extra noise for more change"})
        out.append({"endpoint_id": model_id, "title": spec["title"], "lab": "NovelAI", "category": "text-to-image",
                    "tabs": ["txt2img", "img2img"], "featured": bool(spec.get("featured")),
                    "description": "Anlas, or no Anlas with an Opus subscription up to 1024x1024, 28 steps and one picture",
                    "pricing": "No Anlas with an Opus subscription up to a 1024x1024 area, 28 steps and one picture; "
                               "Anlas otherwise (NovelAI publishes no per-image price)",
                    "price": {"kind": "anlas"}, "uses_forge_sampler": True, "inputs": inputs})
    return out


# ---- prompts ----

def _weight_levels(weight: float) -> int:
    """How many {} or [] (x1.05 each) come closest to an A1111 weight (Metachs' adjustments())."""
    if weight == 1:
        return 1
    if weight <= 0:
        return 25
    if weight < 1:
        weight = 1 / weight
    m = 1.0
    for i in range(25):
        diff = weight - m
        m *= 1.05
        if weight < m and diff <= m - weight:
            return i
    return 25


def to_nai(prompt: str, numeric: bool) -> str:
    """A1111 weights -> NovelAI's. (tag:1.2) becomes 1.2::tag:: on V4 and later (exact) or {{{tag}}} on V3
    (nearest step of x1.05); (tag) becomes {{tag}} and [tag] [[tag]]. Escaped \\( \\) stay as plain brackets.
    Ported from Metachs' prompt_to_nai()."""
    out, states, start, state = "", [], 0, None

    def add(i, end, prefix="", suffix=""):
        nonlocal out, state, start
        if state is None:
            text = prompt[start:i]
        else:
            text = state[3] + prompt[state[0]:i]
        text = f"{prefix}{text}{suffix}"
        if states:
            nxt = states.pop()
            nxt[3] += text
            nxt[0] = end
            state = nxt
        else:
            state = None
            out += text
        start = end

    idx = 0
    while idx < len(prompt) or (state is not None and idx < 1000 + len(prompt)):
        if idx < len(prompt):
            i, c = idx, prompt[idx]
        else:
            c, i = (")" if state[1] == "(" else "]"), len(prompt)
        idx += 1
        if c not in "[]():" or (i > 0 and i < len(prompt) and prompt[i - 1] == "\\"):
            continue
        if c in "[(":
            if state is None:
                add(i, i + 1)
            else:
                state[3] += prompt[state[0]:i]
                state[0] = i + 1
                states.append(state)
            state = [i + 1, c, None, ""]
        elif state is None:
            continue
        elif c == ":":
            state[2] = i
        elif c == "]":
            add(i, i + 1, "[[", "]]")
        elif c == ")":
            if state[2] is not None:
                try:
                    weight = float(prompt[state[2] + 1:i])
                except ValueError:
                    weight = None
                if weight is not None:
                    if abs(weight - 1) < 0.025:
                        add(state[2], i + 1)
                    elif numeric:
                        add(state[2], i + 1, f"{weight:g}::", "::")
                    else:
                        n = _weight_levels(weight)
                        add(state[2], i + 1, "[" * n if weight < 1 else "{" * n, "]" * n if weight < 1 else "}" * n)
                    continue
            add(i, i + 1, "{{", "}}")
    if start < len(prompt):
        add(len(prompt), len(prompt))
    return out.replace("\\(", "(").replace("\\)", ")")


GRID = {c: 0.1 + 0.2 * i for i, c in enumerate("ABCDE")}
CHAR_LINE = re.compile(r"^\s*CHAR\s*:(?:\s*([A-E][1-5]|\d*\.?\d+\s*,\s*\d*\.?\d+|\d)\s*:)?(.*)$", re.I)


def split_characters(prompt: str) -> tuple[str, list[dict]]:
    """V4 and later: lines starting with CHAR: are character prompts (Metachs' syntax). CHAR:B3: places one on a 5x5
    grid (A-E across, 1-5 down), CHAR:0.3,0.6: at an exact spot. Returns (base prompt, [{prompt, center}])."""
    base, chars = [], []
    for line in str(prompt or "").splitlines():
        m = CHAR_LINE.match(line)
        if not m:
            base.append(line)
            continue
        pos, text = (m.group(1) or "").strip(), m.group(2).strip()
        center = {"x": 0.5, "y": 0.5}
        if re.fullmatch(r"[A-E][1-5]", pos, re.I):
            center = {"x": round(GRID[pos[0].upper()], 2), "y": round(0.1 + 0.2 * (int(pos[1]) - 1), 2)}
        elif "," in pos:
            x, y = (float(v) for v in pos.split(","))
            center = {"x": min(max(x, 0.0), 1.0), "y": min(max(y, 0.0), 1.0)}
        chars.append({"prompt": text, "center": center, "placed": bool(pos and not pos.isdigit())})
    return "\n".join(base).strip().strip(","), chars


def snap_size(width: int, height: int) -> tuple[int, int]:
    """Multiples of 64, at most NovelAI's largest area (1792x1728), keeping the shape."""
    w, h = max(64, int(width) // 64 * 64), max(64, int(height) // 64 * 64)
    if w * h > MAX_AREA:
        ratio = w / h
        h = int(math.sqrt(MAX_AREA / ratio)) // 64 * 64
        w = int(h * ratio) // 64 * 64
    return w, h


def free_size(width: int, height: int) -> tuple[int, int]:
    """The largest multiple-of-64 size within the area Opus covers without Anlas (1024x1024), keeping the shape."""
    if width * height <= FREE_AREA:
        return width, height
    ratio = width / height
    h = int(math.sqrt(FREE_AREA / ratio)) // 64 * 64
    w = int(h * ratio) // 64 * 64
    if (w + 64) * h <= FREE_AREA:
        w += 64
    elif w * (h + 64) <= FREE_AREA:
        h += 64
    return w, h


def is_free(width: int, height: int, steps: int, pictures: int) -> bool:
    return width * height <= FREE_AREA and steps <= FREE_STEPS and pictures <= 1


def _b64(uri):
    if isinstance(uri, list):
        uri = uri[0] if uri else None
    if not uri:
        return None
    return uri.split(",", 1)[1] if http.is_data_uri(uri) else uri   # NovelAI takes bare base64


def payload(model: dict, args: dict) -> dict:
    """Normalized arguments (and Forge's sampler and schedule) -> one /ai/generate-image request."""
    model_id = model["endpoint_id"]
    spec = MODELS[model_id]
    version = spec["version"]
    v4 = version >= 4
    prompt, chars = split_characters(args.get("prompt", ""))
    negative, char_negs = split_characters(args.get("negative_prompt", ""))
    if args.get("quality_tags", True) and spec["quality"] and spec["quality"] not in prompt:
        prompt = f"{prompt}, {spec['quality']}" if prompt else spec["quality"]
    prompt, negative = to_nai(prompt, v4), to_nai(negative, v4)
    chars = [dict(c, prompt=to_nai(c["prompt"], v4)) for c in chars]
    char_negs = [dict(c, prompt=to_nai(c["prompt"], v4)) for c in char_negs]

    uc_index = len(spec["uc"])
    labels = [label for label, _ in spec["uc"]]
    if args.get("uc_preset", labels[0] if labels else NO_PRESET) in labels:
        uc_index = labels.index(args.get("uc_preset", labels[0]))
        tags = spec["uc"][uc_index][1]
        negative = f"{tags}, {negative}" if negative else tags

    width, height = snap_size(args.get("width", 832), args.get("height", 1216))
    steps = int(args.get("num_inference_steps", 28))
    sampler = args.get("sampler") or "k_euler_ancestral"
    schedule = args.get("noise_schedule") or ("karras" if sampler == "k_dpmpp_2m" else "native")
    if spec.get("medium"):
        steps, negative, uc_index, sampler, schedule = 14, "", 0, "k_euler_ancestral", "karras"
    if sampler == "ddim":
        sampler = "ddim_v3" if version == 3 else "ddim"
    params = {"params_version": 3, "legacy": False, "width": width, "height": height,
              "scale": float(args.get("guidance_scale", 5.0)), "sampler": sampler, "steps": steps,
              "n_samples": int(args.get("num_images", 1)), "seed": int(args.get("seed", 0)),
              "ucPreset": uc_index, "qualityToggle": bool(args.get("quality_tags", True)),
              "negative_prompt": negative, "cfg_rescale": float(args.get("cfg_rescale", 0.0)),
              "dynamic_thresholding": False, "add_original_image": False, "legacy_v3_extend": False,
              "controlnet_strength": 1, "image_format": "png"}
    if not sampler.startswith("ddim"):
        params["noise_schedule"] = schedule
        if sampler == "k_euler_ancestral" and schedule != "native":
            params.update(deliberate_euler_ancestral_bug=False, prefer_brownian=True)
    if args.get("variety_boost"):   # Metachs: 58 for V4.5 full, 19 otherwise, scaled by the picture's size
        base = 58 if model_id == "nai-diffusion-4-5-full" else 19
        params["skip_cfg_above_sigma"] = base * math.sqrt(width * height / (832 * 1216))
    if v4:
        use_coords = any(c["placed"] for c in chars)
        caps = [{"char_caption": c["prompt"], "centers": [c["center"]]} for c in chars]
        negs = [{"char_caption": (char_negs[i]["prompt"] if i < len(char_negs) else ""), "centers": [c["center"]]}
                for i, c in enumerate(chars)]
        params.update(
            v4_prompt={"caption": {"base_caption": prompt, "char_captions": caps}, "use_coords": use_coords,
                       "use_order": True},
            v4_negative_prompt={"caption": {"base_caption": negative, "char_captions": negs}, "legacy_uc": False},
            characterPrompts=[{"prompt": c["prompt"], "uc": n["char_caption"],
                               "center": c["center"]} for c, n in zip(chars, negs)],
            use_coords=use_coords, legacy_uc=False, autoSmea=False)
    else:
        params.update(sm=False, sm_dyn=False)

    action, model_name = "generate", model_id
    image = _b64(args.get("image_url"))
    if image:
        action = "img2img"
        strength = float(args.get("strength", 0.7))
        params.update(image=image, strength=strength, noise=float(args.get("noise", 0.0)),
                      extra_noise_seed=params["seed"])
        mask = _b64(args.get("mask_url"))
        if mask:   # inpainting runs on the model's -inpainting variant
            action, model_name = "infill", f"{model_id}-inpainting"
            params.update(mask=mask, inpaintImg2ImgStrength=strength)
            if sampler.startswith("ddim"):
                params["sampler"] = "k_euler"
        else:
            params["color_correct"] = True
        params["img2img"] = {"strength": strength, "color_correct": not mask}
    return {"input": prompt, "model": model_name, "action": action, "parameters": params}


# ---- the client ----

class Client:
    def __init__(self, key: str, timeout: float, session=None):
        self.session = session or http.session()
        self.root = http.base_url("novelai", API)
        self.headers = {"Authorization": f"Bearer {key.strip()}", "User-Agent": http.USER_AGENT,
                        "Content-Type": "application/json", "Accept": "*/*"}
        self.timeout = timeout

    def subscription(self) -> dict:
        """{opus, anlas, v5_left}: Opus (free generations), the Anlas balance, the V5 allowance left in percent."""
        r = self.session.get(f"{self.root}/user/subscription", headers=self.headers, timeout=30)
        body = http.check(r, LABEL, "report the subscription", HINTS).json() or {}
        steps = body.get("trainingStepsLeft") or {}
        usage = body.get("usage") or {}
        return {"opus": bool(body.get("active") and (body.get("perks") or {}).get("unlimitedMaxPriority")),
                "anlas": int(steps.get("fixedTrainingStepsLeft", 0) or 0) + int(steps.get("purchasedTrainingSteps", 0)
                                                                                 or 0),
                "v5_left": 0 if usage.get("isNegative") else usage.get("percent")}

    def run(self, model: dict, args: dict, *, on_status=None, should_stop=None) -> Result:
        title = model.get("title", model["endpoint_id"])
        body = payload(model, args)
        if on_status:
            on_status("running", None)
        r = http.blocking(lambda: self.session.post(f"{self.root}/ai/generate-image", json=body, headers=self.headers,
                                                    timeout=self.timeout), should_stop, what=LABEL)
        if getattr(r, "status_code", 200) == 403 and "captcha" in http.error_text(r).lower():
            raise CloudError(TRIAL)
        r = http.check(r, LABEL, f"run {title}", HINTS)
        if on_status:
            on_status("downloading", None)
        files = []
        try:
            with zipfile.ZipFile(io.BytesIO(r.content)) as archive:
                for name in archive.namelist():
                    files.append(archive.read(name))
        except zipfile.BadZipFile:
            raise CloudError(f"NovelAI answered without pictures: {http.error_text(r) or 'not a ZIP'}") from None
        if not files:
            raise CloudError(f"NovelAI answered without pictures for {title}.")
        p = body["parameters"]
        moved = (p["width"], p["height"]) != (args.get("width"), args.get("height"))
        note = f"made at {p['width']}x{p['height']} (NovelAI takes multiples of 64)." if moved else ""
        return Result(images=files, seed=p["seed"], note=note)


PROVIDER = Provider(
    id="novelai", label=LABEL, key_setting="cloud_api_novelai_key", env=("NOVELAI_API_KEY", "NAI_API_KEY"),
    catalog="bundled", refresh=False, key_for_catalog=False, site="https://novelai.net/image",
    make_client=lambda key, timeout: Client(key, timeout),
    price_note="NovelAI publishes no per-image price: no Anlas with Opus within its limits, Anlas otherwise.",
    currency="anlas")
