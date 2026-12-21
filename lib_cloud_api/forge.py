"""Forge glue: settings, the "api" UI preset, the generation hook and the estimate route.

How a cloud generation runs: the Cloud API script's before_process() puts a Job on the processing object when the
"api" UI preset is on (or, without Forge Neo's preset registry, when the accordion's Enable box is ticked). Two
functions that Forge's process_images() calls by name are wrapped: manage_model_and_prompt_cache() skips loading
the local checkpoint, and process_images_inner() runs run() instead of the sampling loop. Processing objects
without a Job, like the img2img pass ADetailer makes for a face, run locally as usual.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from . import infotext, keychain, media, providers, video
from .catalog import load_catalog
from .errors import CloudError
from .layout import apply_layout
from .mapping import ForgeInputs, fit_seed, inputs_by_name, map_native, parse_json_override, plan_slots, slot_args

PRESET_ARCH = "api"
PRESET_NAME = "API"
TITLE = "Cloud API"
SECTION = ("cloud_api", "Cloud API")
STITCH_TITLE = "ImageStitch Integrated"
FAVORITES_KEY = "cloud_api_favorites"


def log(message: str) -> None:
    print(f"[Cloud API] {message}")


@dataclass
class Job:
    endpoint: str
    provider: str = providers.DEFAULT
    options: dict = field(default_factory=dict)     # field -> value from the plain slots
    pictures: dict = field(default_factory=dict)    # field -> PIL picture from the picture slots
    json_text: str = ""
    stitch: list = field(default_factory=list)      # PIL pictures from the ImageStitch gallery
    loras_text: str = ""                            # Civitai: the LoRA box, one LoRA per line


# ---- settings ----

def on_ui_settings() -> None:
    import gradio as gr
    from modules import shared

    move_keys_to_keychain()  # first, so the labels below can say which keys are stored
    options = {}
    for provider in providers.PROVIDERS.values():
        options[provider.key_setting] = shared.OptionInfo(
            "", key_label(provider), gr.Textbox, {"type": "password", "placeholder": key_placeholder(provider)},
            onchange=lambda p=provider: store_key(p), section=SECTION)
    options.update({
        "cloud_api_confirm_above": shared.OptionInfo(
            0.25, "Ask before a Generate estimated above this many US dollars", gr.Number,
            {"precision": 2, "minimum": 0}, section=SECTION),
        "cloud_api_output_format": shared.OptionInfo(
            "png", "Picture format to ask for", gr.Radio, {"choices": ["model default", "png", "jpeg", "webp"]},
            section=SECTION),
        "cloud_api_safety_checker": shared.OptionInfo(
            "model default", "Safety checker (models that let you turn it off)", gr.Radio,
            {"choices": ["model default", "on", "off"]}, section=SECTION),
        "cloud_api_timeout": shared.OptionInfo(
            900, "Give up on a request after (seconds)", gr.Slider, {"minimum": 60, "maximum": 3600, "step": 30},
            section=SECTION),
        "cloud_api_civitai_buzz": shared.OptionInfo(
            "blue", "Civitai: pay with", gr.Radio,
            {"choices": [("Blue Buzz - safe-for-work pictures only", "blue"),
                         ("Yellow Buzz - mature pictures allowed", "yellow")]}, section=SECTION),
        "cloud_api_civitai_confirm_above": shared.OptionInfo(
            250, "Civitai: ask before a Generate estimated above this many Buzz", gr.Number,
            {"precision": 0, "minimum": 0}, section=SECTION),
        "cloud_api_novelai_free": shared.OptionInfo(
            True, "NovelAI: stay within what Opus covers without Anlas (1024x1024 area, 28 steps, one picture)",
            gr.Checkbox, section=SECTION),
        "cloud_api_process_scripts": shared.OptionInfo(
            "Dynamic Prompts, Wildcards", "Scripts that still prepare the prompt before a cloud generation "
            "(comma-separated words from their titles)", section=SECTION),
    })
    for key, info in options.items():
        shared.opts.add_option(key, info)


def key_label(provider) -> str:
    env = " or ".join(provider.env)
    if not keychain.available():
        return f"{provider.label} API key (or set {env}). Saved in config.json as plain text: no system keychain here"
    stored = " · stored ✓" if keychain.get(provider.id) else ""
    return (f"{provider.label} API key{stored}. Kept in the {keychain.name()}, not in config.json; "
            f'type {keychain.FORGET} to forget it. Or set {env}')


def key_placeholder(provider) -> str:
    """What the empty key box shows: dots when a key is stored (the box is emptied once it is), else a hint."""
    if keychain.available() and keychain.get(provider.id):
        return "•" * 16 + "  stored - type a new key to replace it, or - to forget it"
    return f"Paste your {provider.label} key"


def store_key(provider) -> None:
    """Settings applied with something in a key box: move it to the keychain and empty the box (and so config.json,
    which the webui writes right after). "-" forgets the stored key."""
    from modules import shared

    value = str(shared.opts.data.get(provider.key_setting) or "").strip()
    if value == keychain.FORGET:
        if keychain.forget(provider.id):
            log(f"{provider.label} key removed from the {keychain.name()}.")
        shared.opts.data[provider.key_setting] = ""
        return
    if not value or not keychain.available():
        return
    if keychain.put(provider.id, value):
        log(f"{provider.label} key stored in the {keychain.name()}.")
    else:
        log(f"could not store the {provider.label} key in the {keychain.name()}; it stays in config.json.")
        return
    shared.opts.data[provider.key_setting] = ""


def move_keys_to_keychain() -> None:
    """Keys saved in config.json by an earlier version (or while there was no keychain) move to the keychain."""
    from modules import shared

    if not keychain.available():
        return
    moved = []
    for provider in providers.PROVIDERS.values():
        value = str(shared.opts.data.get(provider.key_setting) or "").strip()
        if value and value != keychain.FORGET and keychain.put(provider.id, value):
            shared.opts.data[provider.key_setting] = ""
            moved.append(provider.label)
    if moved:
        try:
            shared.opts.save(shared.config_filename)
        except Exception as e:  # --freeze-settings: the keys stay in config.json too
            log(f"could not rewrite config.json: {e}")
        log(f"moved the {', '.join(moved)} key(s) from config.json to the {keychain.name()}.")


def opt(key: str, default):
    from modules import shared

    value = getattr(shared.opts, key, None)
    return default if value is None else value


def provider_key(provider_id: str) -> str:
    """Settings box (only filled where there is no keychain), then the keychain, then the environment."""
    provider = providers.get(provider_id)
    typed = str(opt(provider.key_setting, "") or "").strip()
    value = ((typed if typed != keychain.FORGET else "") or keychain.get(provider.id)
             or next((os.environ[e] for e in provider.env if os.environ.get(e)), "")
             or next((str(opt(o, "") or "") for o in provider.fallback_options if str(opt(o, "") or "").strip()), ""))
    return str(value).strip()


def remember(**values) -> None:
    """Keep the accordion's choices (provider and model per tab) across restarts: set them and write config.json,
    the way the webui does for quicksettings. Without the write they live only until the webui stops."""
    from modules import shared

    if all(shared.opts.data.get(k) == v for k, v in values.items()):
        return
    shared.opts.data.update(values)
    try:
        shared.opts.save(shared.config_filename)
    except Exception as e:  # --freeze-settings, or a read-only folder: the choice still holds until the webui stops
        log(f"could not save the choice in config.json: {e}")


def favorites() -> list:
    """Favorite model keys ("provider:endpoint"); bare endpoints saved before there were providers are fal's."""
    from modules import shared

    value = shared.opts.data.get(FAVORITES_KEY, [])
    return [providers.model_key(*providers.split_key(f)) for f in value] if isinstance(value, list) else []


def toggle_favorite(key: str) -> list:
    from modules import shared

    favs = favorites()
    favs = [f for f in favs if f != key] if key in favs else [*favs, key]
    shared.opts.data[FAVORITES_KEY] = favs
    shared.opts.save(shared.config_filename)
    return favs


# ---- the "api" UI preset ----

def has_preset_registry() -> bool:
    try:
        from modules_forge import presets
    except ImportError:
        return False
    return hasattr(presets, "register_arch")


def register_preset() -> None:
    """Called from on_ui_settings at every UI build: Forge clears registered presets before each one."""
    try:
        from modules_forge import presets

        if PRESET_ARCH in presets.PresetArch.choices():
            return
        first = {"sampler": "Euler", "scheduler": "Simple", "step": 20, "cfg": 1.0, "width": 0, "height": 0,
                 "batch_size": 1}
        hires = {"sampler": "Use same sampler", "scheduler": "Use same scheduler", "step": 20, "cfg": 1.0,
                 "width": 0, "height": 0}
        presets.register_arch(PRESET_ARCH, {"name": PRESET_NAME, "arch": PRESET_ARCH, "t2i": first, "hr": hires,
                                            "i2i": dict(first)})
    except Exception as e:
        log(f"could not add the {PRESET_NAME} UI preset ({e}); the accordion's Enable box turns cloud generation on")


def is_api_preset(name: str | None) -> bool:
    if not name:
        return False
    try:
        from modules_forge import main_entry
    except ImportError:
        return False
    preset = getattr(main_entry, "ALL_PRESETS", {}).get(name)
    return preset is not None and getattr(preset, "arch", None) == PRESET_ARCH


def current_preset_is_api() -> bool:
    from modules import shared

    return is_api_preset(getattr(shared.opts, "forge_preset", None))


def preset_is_api_for(p) -> bool:
    """Whether this generation runs with the API preset. An HTTP API call can ask for it with override_settings
    {"forge_preset": "API"}: Forge applies override_settings only after the scripts' before_process, so it is read
    here (and any other preset in it turns the cloud off for that call)."""
    wanted = (getattr(p, "override_settings", None) or {}).get("forge_preset")
    return is_api_preset(wanted) if wanted else current_preset_is_api()


# ---- the generation hook ----

def install_hooks() -> None:
    from modules import processing

    inner = processing.process_images_inner
    inner = getattr(inner, "__wrapped__", inner) if getattr(inner, "_sd_cloud_api", False) else inner

    def process_images_inner(p):
        job = getattr(p, "_cloud_api_job", None)
        if job is None:
            return inner(p)
        restore_model_load(p)
        return run(p, job)

    process_images_inner._sd_cloud_api = True
    process_images_inner.__wrapped__ = inner
    processing.process_images_inner = process_images_inner

    manage = getattr(processing, "manage_model_and_prompt_cache", None)
    if manage is not None:
        manage = getattr(manage, "__wrapped__", manage) if getattr(manage, "_sd_cloud_api", False) else manage

        def manage_model_and_prompt_cache(p):
            if getattr(p, "_cloud_api_job", None) is None:
                return manage(p)

        manage_model_and_prompt_cache._sd_cloud_api = True
        manage_model_and_prompt_cache.__wrapped__ = manage
        processing.manage_model_and_prompt_cache = manage_model_and_prompt_cache


SKIP_LOAD_KEY = "skip_load_model_at_start"
_UNSET = object()


def defer_model_load(p) -> None:
    """reForge: process_images() loads the checkpoint before process_images_inner() unless skip_load_model_at_start
    is on, an option it keeps for scripts that replace generation. Turn it on for this cloud job only (in memory, the
    saved setting is untouched); restore_model_load() puts it back as soon as process_images_inner() starts.
    Forge Neo needs none of this: the manage_model_and_prompt_cache() wrapper skips the load."""
    from modules import processing, shared

    if hasattr(processing, "manage_model_and_prompt_cache") or SKIP_LOAD_KEY not in shared.opts.data_labels:
        return
    p._cloud_api_skip_load = shared.opts.data.get(SKIP_LOAD_KEY, _UNSET)
    shared.opts.data[SKIP_LOAD_KEY] = True


def restore_model_load(p) -> None:
    from modules import shared

    saved = getattr(p, "_cloud_api_skip_load", None)
    if saved is None:
        return
    if saved is _UNSET:
        shared.opts.data.pop(SKIP_LOAD_KEY, None)
    else:
        shared.opts.data[SKIP_LOAD_KEY] = saved
    del p._cloud_api_skip_load


def stitch_pictures(p) -> list:
    """The pictures in ImageStitch Integrated's gallery, when it is on; read from its script arguments."""
    for script in getattr(p.scripts, "alwayson_scripts", []) if p.scripts is not None else []:
        if script.title() != STITCH_TITLE:
            continue
        args = p.script_args[script.args_from:script.args_to]
        if len(args) < 2 or not args[0] or not args[1]:
            return []
        gallery = args[1]
        if isinstance(gallery[0], str):  # pictures sent through the HTTP API come as base64
            from modules.api import api as forge_api

            return [forge_api.decode_base64_to_image(g) for g in gallery]
        return [item[0] if isinstance(item, (list, tuple)) else item for item in gallery]
    return []


def _run_prompt_scripts(p) -> None:
    """process() of the scripts that prepare prompts (Dynamic Prompts...): others expect a local model."""
    if p.scripts is None:
        return
    from modules import errors

    wanted = [w.strip().lower() for w in str(opt("cloud_api_process_scripts", "")).split(",") if w.strip()]
    for script in p.scripts.alwayson_scripts:
        title = script.title().lower()
        if title == TITLE.lower() or not any(w in title for w in wanted):
            continue
        try:
            script.process(p, *p.script_args[script.args_from:script.args_to])
        except Exception:
            errors.report(f"Error running process: {script.filename}", exc_info=True)


def _settings_args(model: dict) -> dict:
    by, out = inputs_by_name(model), {}
    fmt = opt("cloud_api_output_format", "png")
    if fmt != "model default" and fmt in (by.get("output_format", {}).get("enum") or []):
        out["output_format"] = fmt
    checker = opt("cloud_api_safety_checker", "model default")
    if checker != "model default" and "enable_safety_checker" in by:
        out["enable_safety_checker"] = checker == "on"
    return out


def _groups(prompts, negatives, seeds):
    """Runs of pictures that share a prompt: one request can make them all."""
    out = []
    for prompt, negative, seed in zip(prompts, negatives, seeds):
        if out and out[-1][0] == prompt and out[-1][1] == negative:
            out[-1][3] += 1
        else:
            out.append([prompt, negative, seed, 1])
    return out


def _status(title: str, label: str):
    from modules.shared import state

    def report(phase, position):
        if phase == "queued":
            state.textinfo = f"{title}: waiting in {label}'s queue" + (f" (position {position})" if position else "")
        elif phase == "running":
            state.textinfo = f"{title}: generating at {label}"
        else:
            state.textinfo = f"{title}: downloading"
    return report


def run(p, job: Job):
    from modules import images, processing, scripts
    from modules.shared import opts, state

    provider = providers.get(job.provider)
    catalog = load_catalog(provider.id)
    model = catalog.get(job.endpoint)
    if model is None:
        raise CloudError(f"Cloud API: {job.endpoint} is not in the {provider.label} model list. Pick another model, "
                         "or press 🔄 to download the list again.")
    key = provider_key(provider.id)
    civitai_setup = None
    if provider.id == "civitai":
        from .civitai_local import Setup

        if not key:
            provider.client(key, 0)   # raises the "no key" message
        civitai_setup = Setup(p, model, job.loras_text, key)
        model = civitai_setup.model
    title = model.get("title", job.endpoint)
    tab = "img2img" if hasattr(p, "init_images") else "txt2img"
    plan = plan_slots(model, tab)
    novelai_extra = _novelai_setup(p, title) if provider.id == "novelai" else None

    try:
        extra = parse_json_override(job.json_text)
    except ValueError as e:
        raise CloudError(str(e)) from None
    options = slot_args(plan, job.options)
    for slot in plan.slots:
        if slot.kind == "picture" and slot.required and slot.name not in job.pictures:
            raise CloudError(f"{title} needs a picture in “{slot.label}” (Cloud API → Model options).")
    pictures = {name: ([_picture_uri(img)] if _slot(plan, name).is_list else _picture_uri(img))
                for name, img in job.pictures.items()}

    init = mask = None
    if tab == "img2img" and getattr(p, "init_images", None):
        init = images.resize_image(p.resize_mode, p.init_images[0], p.width, p.height)
        if getattr(p, "image_mask", None) is not None:
            resized = images.resize_image(p.resize_mode, p.image_mask, p.width, p.height)
            mask = media.mask_to_data_uri(resized, invert=bool(getattr(p, "inpainting_mask_invert", 0)))
    sources = {"init": [media.to_data_uri(init)] if init is not None else [],
               "extra": [media.to_data_uri(img) for img in job.stitch], "mask": [mask] if mask else []}

    p.sd_model_name, p.sd_model_hash, p.sd_vae_name, p.sd_vae_hash = title, "", None, None
    seed, subseed = processing.get_fixed_seed(p.seed), processing.get_fixed_seed(p.subseed)
    p.setup_prompts()
    p.all_seeds = [int(seed) + i for i in range(len(p.all_prompts))]
    p.all_subseeds = [int(subseed) + i for i in range(len(p.all_prompts))]
    _run_prompt_scripts(p)

    client = provider.client(key, float(opt("cloud_api_timeout", 900)))
    if civitai_setup is not None:
        client.mature = opt("cloud_api_civitai_buzz", "blue") == "yellow"
    settings = _settings_args(model)
    state.job_count = p.n_iter
    out, texts, seeds, prompts, negatives = [], [], [], [], []
    video_paths = []
    size = p.batch_size

    for n in range(p.n_iter):
        if state.interrupted or getattr(state, "stopping_generation", False):
            break
        p.iteration = n
        p.prompts = p.all_prompts[n * size:(n + 1) * size]
        p.negative_prompts = p.all_negative_prompts[n * size:(n + 1) * size]
        p.seeds = p.all_seeds[n * size:(n + 1) * size]
        made, clips = [], []
        for prompt, negative, group_seed, count in _groups(p.prompts, p.negative_prompts, p.seeds):
            sent_prompt, loras = prompt, {}
            if civitai_setup is not None:   # <lora:...> tags become Civitai LoRAs; the infotext keeps them
                sent_prompt, loras = civitai_setup.prompt_loras(prompt)
            f = ForgeInputs(tab=tab, prompt=sent_prompt, negative_prompt=negative, width=p.width, height=p.height,
                            seed=group_seed, batch_size=count, steps=p.steps, cfg_scale=p.cfg_scale,
                            denoising_strength=getattr(p, "denoising_strength", None) or 0.75,
                            init_images=len(sources["init"]), extra_images=len(sources["extra"]),
                            has_mask=bool(sources["mask"]))
            mapping = map_native(model, f)
            if mapping.missing:
                raise CloudError(_missing_message(title, mapping.missing))
            layout = apply_layout(model, mapping.args.get("prompt", sent_prompt))
            if layout.dropped:
                log(f"{title} cannot take these Regional Boxes items, left out: {', '.join(layout.dropped)}")
            args = dict(mapping.args)
            if "prompt" in args:
                args["prompt"] = layout.prompt
            for name, wanted in mapping.media.items():
                urls = [u for src in wanted for u in sources[src]]
                args[name] = urls if inputs_by_name(model)[name].get("is_list") else urls[0]
            args.update(layout.args)
            if novelai_extra:
                args.update(novelai_extra)
            if civitai_setup is not None:
                args.update(civitai_setup.extra)
                if loras:
                    args["loras"] = loras
                for note in dict.fromkeys(civitai_setup.notes):
                    log(f"{title}: {note}")
                    _comment(p, f"Civitai: {note}.")
                civitai_setup.notes.clear()
            args.update(settings)
            args.update(options)
            args.update(pictures)
            args.update(extra)
            for call in range(mapping.calls):
                request = dict(args)
                if "seed" in request and "seed" not in extra:  # a seed in Advanced JSON wins, as any key there
                    request["seed"] = fit_seed(model, int(group_seed) + call * mapping.per_call)
                if "num_images" in request:
                    request["num_images"] = min(mapping.per_call, count - call * mapping.per_call)
                state.textinfo = f"{title}: sending the request"
                result = client.run(model, request, on_status=_status(title, provider.label),
                                    should_stop=lambda: bool(state.interrupted))
                if result.note:
                    log(f"{title}: {result.note}")
                    if provider.id in ("civitai", "novelai"):   # Buzz spent, sizes changed: under the picture too
                        _comment(p, f"{provider.label}: {result.note}")
                returned_seed = result.seed if result.seed is not None else request.get("seed")
                for data in result.images:
                    made.append((media.from_bytes(data), prompt, negative,
                                 returned_seed if returned_seed is not None else group_seed, request))
                for data in result.videos:
                    clips.append((data, prompt, negative,
                                  returned_seed if returned_seed is not None else group_seed, request))

        for index, (img, prompt, negative, pic_seed, request) in enumerate(made):
            pp = _postprocess_args(scripts, img, index)
            if p.scripts is not None:
                p.scripts.postprocess_image(p, pp)
            img = pp.image
            text = infotext.build(prompt=prompt, negative_prompt=negative, width=img.width, height=img.height,
                                  seed=pic_seed, provider=provider.id, endpoint=model["endpoint_id"], title=title,
                                  options={**options, **extra}, request=request)
            if opts.samples_save and not p.do_not_save_samples:
                images.save_image(img, p.outpath_samples, "", pic_seed, prompt, opts.samples_format, info=text, p=p)
            out.append(img)
            texts.append(text)
            seeds.append(pic_seed)
            prompts.append(prompt)
            negatives.append(negative)
        for data, prompt, negative, clip_seed, request in clips:
            poster = video.first_frame(data)
            width, height = poster.size if poster is not None else (p.width, p.height)
            text = infotext.build(prompt=prompt, negative_prompt=negative, width=width, height=height, seed=clip_seed,
                                  provider=provider.id, endpoint=model["endpoint_id"], title=title,
                                  options={**options, **extra}, request=request, output="video")
            folder = getattr(opts, "outdir_samples", "") or getattr(opts, "outdir_videos", "") or p.outpath_samples
            path = video.save(data, folder, seed=clip_seed, info=text, save_txt=bool(getattr(opts, "save_txt", False)))
            log(f"{title}: video saved to {path}")
            video_paths.append((path, text))
            if poster is not None:  # the first frame stands for the clip in the gallery and in PNG Info
                out.append(poster)
                texts.append(text)
                seeds.append(clip_seed)
                prompts.append(prompt)
                negatives.append(negative)
        state.nextjob()

    first = 0
    if len(out) > 1 and opts.return_grid and not getattr(p, "do_not_save_grid", False) and not video_paths:
        grid = images.image_grid(out, p.batch_size)
        if opts.grid_save:
            images.save_image(grid, p.outpath_grids, "grid", seeds[0], prompts[0], opts.grid_format, info=texts[0],
                              short_filename=not opts.grid_extended_filename, p=p, grid=True)
        out.insert(0, grid)
        texts.insert(0, texts[0])
        first = 1
    res = processing.Processed(p, out, seeds[0] if seeds else seed, texts[0] if texts else "",
                               all_prompts=prompts or None, all_negative_prompts=negatives or None,
                               all_seeds=seeds or None, index_of_first_image=first, infotexts=texts)
    if video_paths:
        _show_videos(p, res, video_paths)
    if p.scripts is not None:
        p.scripts.postprocess(p, res)
    return res


def _show_videos(p, res, saved: list) -> None:
    """Hand the saved clips to the webui's own player. Forge Neo shows Processed.video_path in place of the
    gallery; reForge looks a generation's files up by Processed.media, kept by modules_forge.media.remember()
    (which the replaced sampling loop would have called)."""
    res.video_path = saved[0][0]
    try:
        from modules_forge import media as webui_media
    except Exception:  # Forge Neo: no such module
        return
    if hasattr(webui_media, "MediaResult") and hasattr(webui_media, "remember"):
        try:
            res.media = [webui_media.MediaResult(kind="video", path=path, infotext=text) for path, text in saved]
            webui_media.remember(p, res)
        except Exception as e:  # an older reForge with another shape: the clip is saved all the same
            log(f"the video player could not be given the clip: {e}")


def _novelai_setup(p, title: str) -> dict:
    """NovelAI: one generation per click (its terms), Opus' no-Anlas limits when Settings ask for them, and Forge's
    sampler and schedule. Returns the extra request arguments."""
    from .providers import novelai

    if int(getattr(p, "n_iter", 1) or 1) > 1:
        raise CloudError("NovelAI's terms ask for every generation to be started by a person: set Batch count to 1 "
                         "(Batch size can go up to 4 pictures in one request).")
    if opt("cloud_api_novelai_free", True):
        width, height = novelai.snap_size(p.width, p.height)
        free_w, free_h = novelai.free_size(width, height)
        if (free_w, free_h) != (width, height):
            p.width, p.height = free_w, free_h
            _comment(p, f"NovelAI: size reduced to {free_w}x{free_h} to stay within what Opus covers without Anlas "
                        "(Settings → Cloud API).")
        if p.steps > novelai.FREE_STEPS:
            p.steps = novelai.FREE_STEPS
            _comment(p, f"NovelAI: steps reduced to {novelai.FREE_STEPS} to stay within what Opus covers without Anlas.")
        if p.batch_size > 1:
            p.batch_size = 1
            _comment(p, "NovelAI: one picture per Generate to stay within what Opus covers without Anlas.")
    extra = {}
    sampler = novelai.sampler_for(getattr(p, "sampler_name", ""))
    if sampler:
        extra["sampler"] = sampler
    elif getattr(p, "sampler_name", ""):
        _comment(p, f"NovelAI has no {p.sampler_name} sampler; Euler a was used.")
    schedule = novelai.schedule_for(getattr(p, "scheduler", ""))
    if schedule:
        extra["noise_schedule"] = schedule
    return extra


def _comment(p, text: str) -> None:
    """A line shown under the picture's parameters (Processed.comments), where the webui has it."""
    if hasattr(p, "comment"):
        try:
            p.comment(text)
        except Exception:
            pass


def _slot(plan, name):
    return next(s for s in plan.slots if s.name == name)


def _picture_uri(picture) -> str:
    """A picture box's value as the request takes it: a PIL picture from the page, or, through the HTTP API, a URL,
    a data URI or bare base64 (as Forge's own API takes init_images)."""
    if not isinstance(picture, str):
        return media.to_data_uri(picture)
    text = picture.strip()
    if text.startswith(("data:", "http://", "https://")):
        return text
    import base64

    return media.to_data_uri(media.from_bytes(base64.b64decode(text)))


def _postprocess_args(scripts_module, image, index):
    try:
        return scripts_module.PostprocessImageArgs(image, index)
    except TypeError:  # A1111 and reForge take only the picture
        return scripts_module.PostprocessImageArgs(image)


def _missing_message(title: str, missing: list) -> str:
    hints = {"image_url": "a picture in img2img", "image_urls": "a picture in img2img or in ImageStitch",
             "reference_image_urls": "pictures in ImageStitch Integrated",
             "reference_image_url": "a picture in img2img", "mask_url": "an inpaint mask (Inpaint tab)",
             "mask_image_url": "an inpaint mask (Inpaint tab)"}
    needs = [hints.get(name, name) for name in missing]
    return f"{title} needs {' and '.join(needs)}."


# ---- reForge's Video tab ----

def cloud_job_wanted(p) -> bool:
    """Whether this processing object will run in the cloud: the Cloud API script among its scripts, switched on
    (API preset, or the Enable box), with a model picked. Read from the script arguments, before before_process."""
    runner = getattr(p, "scripts", None)
    script = next((s for s in getattr(runner, "alwayson_scripts", []) or [] if s.title() == TITLE), None)
    if script is None or script.args_from is None:
        return False
    args = list(getattr(p, "script_args", []) or [])[script.args_from:script.args_to]
    if len(args) < 2 or not args[1]:
        return False
    return current_preset_is_api() if has_preset_registry() else bool(args[0])


def patch_media_refusal() -> None:
    """reForge's Video tab refuses to run unless its checkpoint list holds a video model, before any script runs.
    A cloud generation needs no local model, so the refusal is skipped for it, in memory only (no webui file is
    changed). Without that tab (Forge Neo) there is nothing to do."""
    try:
        from modules import ui_media_tabs
    except Exception:
        return
    original = getattr(ui_media_tabs, "refusal", None)
    if original is None or getattr(original, "cloud_api", False):
        return

    def refusal(tabname, p):
        if tabname == "video" and cloud_job_wanted(p):
            return None
        return original(tabname, p)

    refusal.cloud_api = True
    ui_media_tabs.refusal = refusal


# ---- the estimate route (asked by the page before a cloud Generate) ----

def add_routes(app) -> None:
    from fastapi import Body

    from .costs import run_estimate
    from .slots_ui import by_kind

    @app.post("/sd-cloud-api/v1/estimate")
    def estimate(payload: dict = Body(...)):  # noqa: B008  (FastAPI's way of declaring a JSON body)
        provider_id, endpoint = providers.split_key(str(payload.get("model") or payload.get("endpoint") or ""))
        catalog = load_catalog(provider_id)
        model = catalog.get(endpoint)
        if model is None:
            return {"usd": None, "confirm": False, "message": "", "images": 0}
        tab = "img2img" if payload.get("tab") == "img2img" else "txt2img"
        if providers.get(provider_id).currency == "buzz":
            return civitai_estimate(model, tab, payload)
        if providers.get(provider_id).currency == "anlas":
            return novelai_estimate(model, payload)
        dropdowns = payload.get("dropdowns") or []
        toggles = payload.get("toggles") or []
        slots = by_kind(plan_slots(model, tab))
        options = {s.name: v for s, v in zip(slots["dropdown"], dropdowns) if v not in (None, "", "(model default)")}
        options.update({s.name: bool(v) for s, v in zip(slots["toggle"], toggles) if isinstance(v, bool)})
        return run_estimate(model, catalog.price(model["endpoint_id"]), tab=tab,
                            width=int(payload.get("width") or 1024), height=int(payload.get("height") or 1024),
                            batch_size=int(payload.get("batch_size") or 1), batch_count=int(payload.get("batch_count") or 1),
                            options=options, limit=float(opt("cloud_api_confirm_above", 0.25)),
                            price_note=providers.get(provider_id).price_note)


def civitai_estimate(model: dict, tab: str, payload: dict) -> dict:
    """The estimate route for Civitai: one request priced by Civitai itself (whatif), times the batch count."""
    from .civitai_local import selected_checkpoint
    from .providers import civitai

    key = provider_key("civitai")
    if not key:
        return {"usd": None, "buzz": None, "confirm": False, "message": "", "images": 0}
    batch_size = max(1, int(payload.get("batch_size") or 1))
    batch_count = max(1, int(payload.get("batch_count") or 1))
    images = batch_size * batch_count
    try:
        if civitai.is_local(model):
            model = selected_checkpoint(civitai.Site(key))
        mapping = map_native(model, ForgeInputs(tab=tab, prompt="estimate", width=int(payload.get("width") or 1024),
                                                height=int(payload.get("height") or 1024), batch_size=batch_size,
                                                init_images=0))
        client = providers.get("civitai").client(key, 60)
        client.mature = opt("cloud_api_civitai_buzz", "blue") == "yellow"
        one = client.estimate(model, mapping.args)
    except Exception as e:  # no estimate: ask, saying why
        return {"usd": None, "buzz": None, "confirm": True, "images": images,
                "message": f"Civitai could not price this Generate ({e})."}
    title = model.get("title", model["endpoint_id"])
    plural = "1 picture" if images == 1 else f"{images} pictures"
    if one["buzz"] is None:
        return {"usd": None, "buzz": None, "confirm": True, "images": images,
                "message": f"{plural} with {title}. Civitai gave no price."}
    total = one["buzz"] * mapping.calls * batch_count
    limit = float(opt("cloud_api_civitai_confirm_above", 250))
    paid = "yellow" if client.mature else "blue"
    if one["insufficient"]:
        return {"usd": None, "buzz": total, "confirm": True, "images": images,
                "message": f"{plural} with {title}: about {total:g} Buzz, more {paid} Buzz than the account has."}
    over = total > limit
    return {"usd": None, "buzz": total, "confirm": over, "images": images,
            "message": f"{plural} with {title}: about {total:g} {paid} Buzz"
                       + (f", above your {limit:g} Buzz limit." if over else ".")}


def novelai_estimate(model: dict, payload: dict) -> dict:
    """The estimate route for NovelAI: no Anlas with Opus within its limits, else Anlas (the API gives no price)."""
    from .providers import novelai

    title = model.get("title", model["endpoint_id"])
    if int(payload.get("batch_count") or 1) > 1:   # refused at Generate; nothing to ask
        return {"usd": None, "confirm": False, "message": "", "images": 0}
    key = provider_key("novelai")
    width, height = novelai.snap_size(int(payload.get("width") or 832), int(payload.get("height") or 1216))
    steps = int(payload.get("steps") or 28)
    pictures = max(1, int(payload.get("batch_size") or 1))
    if opt("cloud_api_novelai_free", True):
        width, height = novelai.free_size(width, height)
        steps, pictures = min(steps, novelai.FREE_STEPS), 1
    try:
        sub = novelai.Client(key, 30).subscription() if key else None
    except Exception as e:
        return {"usd": None, "confirm": True, "images": pictures, "message": f"NovelAI: could not read the account ({e})."}
    if sub is None:
        return {"usd": None, "confirm": False, "message": "", "images": pictures}
    if not sub["opus"] and not sub["anlas"]:   # a new account: the site's trial does not work through the API
        return {"usd": None, "confirm": True, "images": pictures,
                "message": f"NovelAI will refuse this: the account has no Opus subscription and no Anlas. {novelai.TRIAL}"}
    v5_out = novelai.MODELS.get(model["endpoint_id"], {}).get("version") == 5 and not (sub.get("v5_left") or 0)
    if sub["opus"] and novelai.is_free(width, height, steps, pictures) and not v5_out:
        return {"usd": None, "confirm": False, "images": pictures, "message": f"{title}: covered by Opus, no Anlas."}
    why = "V5 allowance used up" if v5_out else ("no Opus subscription" if not sub["opus"] else
                                                   "beyond the size, steps or pictures Opus covers without Anlas")
    return {"usd": None, "confirm": True, "images": pictures,
            "message": f"{pictures} picture(s) with {title} at {width}x{height}, {steps} steps: costs Anlas ({why}). "
                       f"NovelAI gives no price in advance; you have {sub['anlas']:,} Anlas."}
