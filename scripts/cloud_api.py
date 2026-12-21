"""Cloud API: generate with hosted models (fal, WaveSpeed, Replicate, OpenRouter, Google AI Studio, OpenAI) from
the txt2img and img2img tabs.

This file builds the Cloud API accordion and wires it to Forge. The "API" UI preset is the one switch: with it on,
Generate becomes "Generate (API)" and every picture comes from the model picked here; with any other preset Forge
generates locally as usual. Without Forge Neo's preset registry (reForge, an older Forge Neo) an Enable box in the
accordion is the switch instead. The generation itself runs in lib_cloud_api/forge.py.
"""

import json
import os
import sys

import gradio as gr
from modules import script_callbacks, scripts, shared

EXT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

from lib_cloud_api import forge, providers  # noqa: E402
from lib_cloud_api.catalog import Catalog, load_catalog, output_kind, save_downloaded  # noqa: E402
from lib_cloud_api.describe import describe  # noqa: E402
from lib_cloud_api.errors import CloudError  # noqa: E402
from lib_cloud_api.layout import layout_format  # noqa: E402
from lib_cloud_api.mapping import plan_slots  # noqa: E402
from lib_cloud_api.slots_ui import ORDER, POOL, collect, pool_size, updates  # noqa: E402

# Gradio 6 takes a component out of the page with visible=False; "hidden" keeps it there, out of sight
HIDDEN = "hidden" if int(gr.__version__.split(".")[0]) >= 6 else False
STAR, NO_STAR, REFRESH, SEARCH = "★", "☆", "🔄", "🔍"
LOCKED_HINT = "Switch the **UI Preset** to **API** to generate with hosted models. Any other preset generates locally."

_generate_buttons = {}
_forge_controls = {}     # Forge's Sampling steps and CFG Scale sliders, which Civitai models set to their family's
FORGE_CONTROL_IDS = ("txt2img_steps", "txt2img_cfg_scale", "img2img_steps", "img2img_cfg_scale")


_preset_box = []         # Forge Neo's UI Preset dropdown, once created
_preset_wiring = []      # accordion wiring that waits for it: Forge builds it after the tabs' scripts


def _grab_components(component, **kwargs):
    elem_id = kwargs.get("elem_id")
    if elem_id in ("txt2img_generate", "img2img_generate", "video_generate"):
        _generate_buttons[elem_id] = component
    elif elem_id in FORGE_CONTROL_IDS:
        _forge_controls[elem_id] = component
    elif elem_id == "forge_ui_preset":
        _preset_box[:] = [component]
        for wire in _preset_wiring:
            wire(component)
        _preset_wiring.clear()


def _when_preset_box(wire):
    """Run wire(dropdown) now if the UI Preset dropdown exists, else as soon as Forge creates it."""
    if _preset_box:
        wire(_preset_box[0])
    else:
        _preset_wiring.append(wire)


script_callbacks.on_after_component(_grab_components)
script_callbacks.on_ui_settings(forge.on_ui_settings)
if forge.has_preset_registry():
    script_callbacks.on_ui_settings(forge.register_preset)
def _on_app_started(_demo, app):
    forge.add_routes(app)
    forge.patch_media_refusal()


script_callbacks.on_app_started(_on_app_started)
forge.install_hooks()


def _provider_choices(kind: str) -> list:
    """(label, id) of the providers the Image / Video switch lists."""
    return [(p.label, p.id) for p in providers.for_kind(kind)]


def _video_provider(tab: str) -> str:
    """The provider to show when Video is picked with one that has no videos: the last one used for videos."""
    saved = shared.opts.data.get(f"cloud_api_provider_{tab}_video")
    return saved if saved in providers.PROVIDERS and providers.get(saved).video else "fal"
KIND_CHOICES = [("Image", "image"), ("Video", "video")]
EMPTY_DESCRIPTION = {"info": "", "mapping": "", "footer": "", "ignored": [], "json_label": "Advanced JSON",
                     "json_help": ""}


def _choices(tab: str, provider_id: str, kind: str = "image") -> list:
    """(label, "provider:endpoint") for the provider's models of one kind (image or video) usable in the tab."""
    favs = {e for p, e in map(providers.split_key, forge.favorites()) if p == provider_id}
    return [(Catalog.label(m, m["endpoint_id"] in favs), providers.model_key(provider_id, m["endpoint_id"]))
            for m in load_catalog(provider_id).models_for(tab, favs, kind)]


def _initial_kind(tab: str) -> str:
    saved = shared.opts.data.get(f"cloud_api_kind_{tab}")
    if saved in ("image", "video"):
        return saved
    _p, m = _lookup(shared.opts.data.get(f"cloud_api_model_{tab}"))
    return output_kind(m) if m else "image"


def _model_memory(tab: str, provider_id: str, kind: str) -> str:
    """Where the last model of a provider and kind is kept (images keep the key they had before videos)."""
    return f"cloud_api_model_{tab}_{provider_id}" + ("_video" if kind == "video" else "")


def _initial_provider(tab: str) -> str:
    saved = shared.opts.data.get(f"cloud_api_provider_{tab}")
    if saved in providers.PROVIDERS:
        return saved
    return providers.split_key(shared.opts.data.get(f"cloud_api_model_{tab}"))[0]


def _initial_model(tab: str, provider_id: str, choices: list, current: str | None = None,
                   kind: str = "image") -> str | None:
    keys = [value for _, value in choices]
    for wanted in (current, shared.opts.data.get(_model_memory(tab, provider_id, kind)),
                   shared.opts.data.get(f"cloud_api_model_{tab}")):
        if wanted:
            key = providers.model_key(*providers.split_key(wanted))
            if key in keys:
                return key
    return keys[0] if keys else None


def _lookup(key: str | None):
    """(provider, model dict or None) for a dropdown value."""
    provider_id, endpoint = providers.split_key(key)
    return providers.get(provider_id), (load_catalog(provider_id).get(endpoint) if key else None)


def _empty_note(provider, kind: str = "image") -> str:
    catalog = load_catalog(provider.id)
    if catalog.source:
        if kind == "video" and not any(output_kind(m) == "video" for m in catalog.models):
            if provider.video and provider.refresh:   # a list downloaded before videos were offered
                return f"No {provider.label} video models in the list yet: press {REFRESH} to download it again."
            return f"{provider.label} has no video models."
        return f"No {provider.label} {'video ' if kind == 'video' else ''}model fits this tab."
    if provider.key_for_catalog:
        return (f"**No {provider.label} models yet.** Add your {provider.label} key in Settings → Cloud API, apply, "
                f"then press {REFRESH} to download the model list.")
    return f"No {provider.label} model list. Press {REFRESH} to download it."


def _key_note(provider) -> str:
    note = ""
    if provider.id == "civitai":
        note = ("  \nPaid with **yellow Buzz**: mature pictures allowed." if forge.opt("cloud_api_civitai_buzz", "blue")
                == "yellow" else "  \nPaid with **blue Buzz**: safe-for-work pictures only. Civitai withholds a "
                "picture that comes out mature, and the Buzz may still be spent (Settings → Cloud API to pay with "
                "yellow Buzz).")
    if forge.provider_key(provider.id):
        return note
    return f"  \n⚠ No {provider.label} key yet: add it in Settings → Cloud API to generate." + note


def _model_label(tab: str, choices: list, kind: str = "image") -> str:
    return f"{'Video model' if kind == 'video' else 'Model'} · {len(choices)} for {tab}"


def _state(tab: str, active: bool, key: str | None, ignored: list, layout: str = "") -> str:
    provider_id, endpoint = providers.split_key(key) if key else (_initial_provider(tab), "")
    return json.dumps({"tab": tab, "active": bool(active), "provider": provider_id, "model": key or "",
                       "endpoint": endpoint, "layout": layout, "ignored": ignored if active else []})


class CloudApiScript(scripts.Script):
    # reForge: also show in its Video tab, with an instance of its own (Forge Neo has no such tab and ignores this)
    media_tabs = ("video",)

    def title(self):
        return forge.TITLE

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        from modules.ui_components import ToolButton

        video_tab = getattr(self, "tabname", None) == "video"   # reForge's Video tab
        tab = "video" if video_tab else ("img2img" if is_img2img else "txt2img")   # memory, labels, page state
        mtab = "img2img" if is_img2img else "txt2img"   # which models fit and how Forge's controls map
        registry = forge.has_preset_registry()
        active0 = forge.current_preset_is_api() if registry else False
        kind0 = "video" if video_tab else _initial_kind(tab)
        provider0 = _initial_provider(tab)
        if kind0 == "video" and not providers.get(provider0).video:
            provider0 = _video_provider(tab)
        choices = _choices(mtab, provider0, kind0)
        model0 = _initial_model(tab, provider0, choices, kind=kind0)
        _p0, m0 = _lookup(model0)
        d0 = describe(m0, mtab) if m0 else dict(EMPTY_DESCRIPTION, info=_empty_note(providers.get(provider0), kind0))
        d0 = dict(d0, info=d0["info"] + _key_note(providers.get(provider0)))
        ups0 = updates(plan_slots(m0, mtab)) if m0 else [{"visible": False} for _ in range(sum(POOL.values()))]

        with gr.Accordion(label=_accordion_label(active0, registry), open=active0, elem_id=self.elem_id("accordion"),
                          elem_classes=["cxa-accordion"]) as accordion:
            enable = gr.Checkbox(label="Enable cloud generation", value=False, visible=not registry,
                                 elem_id=self.elem_id("enable"))
            hint = gr.Markdown(LOCKED_HINT, visible=registry and not active0, elem_classes=["cxa-hint"])
            use_preset = gr.Button("Use the API preset", visible=registry and not active0, size="sm",
                                   elem_classes=["cxa-use-preset"])
            with gr.Group(visible=active0 or not registry, elem_classes=["cxa-body"]) as body:
                with gr.Row(equal_height=True):
                    provider = gr.Dropdown(label="Provider", choices=_provider_choices(kind0), value=provider0, scale=1,
                                           min_width=140, elem_id=self.elem_id("provider"))
                    if video_tab:  # only videos here: a fixed value, not a hidden radio (Gradio 6 can show it again)
                        kind = gr.State("video")
                    else:
                        kind = gr.Radio(label="Output", choices=KIND_CHOICES, value=kind0, scale=1, min_width=190,
                                        elem_id=self.elem_id("kind"), elem_classes=["cxa-kind"])
                    model = gr.Dropdown(label=_model_label(tab, choices, kind0), choices=choices, value=model0,
                                        scale=5, elem_id=self.elem_id("model"))
                    favorite = ToolButton(STAR if model0 in forge.favorites() else NO_STAR,
                                          elem_id=self.elem_id("favorite"), tooltip="Favorite: show it first")
                    refresh = ToolButton(REFRESH, elem_id=self.elem_id("refresh"),
                                         tooltip="Download this provider's model list again (Civitai: show the Buzz "
                                                 "balance)")
                with gr.Group(visible=provider0 == "civitai", elem_classes=["cxa-civitai"]) as civitai_box:
                    with gr.Row(equal_height=True, elem_classes=["cxa-civitai-row"]):
                        ckpt_search = gr.Textbox(label="Civitai checkpoint", scale=5, lines=1, max_lines=1,
                                                 elem_id=self.elem_id("ckpt_search"),
                                                 placeholder="Search Civitai checkpoints, or paste a link, AIR or id")
                        ckpt_go = ToolButton(SEARCH, elem_id=self.elem_id("ckpt_go"), tooltip="Search Civitai")
                        version = gr.Dropdown(label="Version", choices=[], value=None, scale=2, min_width=160,
                                              elem_id=self.elem_id("version"))
                    with gr.Row(equal_height=True, elem_classes=["cxa-civitai-row"]):
                        lora_search = gr.Textbox(label="Civitai LoRA", scale=5, lines=1, max_lines=1,
                                                 elem_id=self.elem_id("lora_search"),
                                                 placeholder="Search Civitai LoRAs, or paste a link, AIR or id")
                        lora_go = ToolButton(SEARCH, elem_id=self.elem_id("lora_go"), tooltip="Search Civitai LoRAs")
                        lora_found = gr.Dropdown(label="Add a LoRA", choices=[], value=None, scale=2, min_width=160,
                                                 elem_id=self.elem_id("lora_found"))
                    loras_box = gr.Textbox(label="LoRAs · one per line, :weight at the end (<lora:…> tags in the "
                                                 "prompt work too)", lines=2, elem_id=self.elem_id("loras"), elem_classes=["cxa-loras"],
                                           placeholder="urn:air:sdxl:lora:civitai:123@456:0.8")
                info = gr.Markdown(d0["info"], elem_classes=["cxa-info"])
                mapping = gr.Markdown(d0["mapping"], elem_classes=["cxa-mapping"])
                slots = []
                with gr.Group(elem_classes=["cxa-options"]):
                    gr.Markdown("**Model options**", elem_classes=["cxa-options-title"])
                    k = 0
                    for slot_kind in ORDER:
                        with gr.Row(elem_classes=["cxa-slot-row", f"cxa-slots-{slot_kind}"]):
                            for i in range(POOL[slot_kind]):
                                slots.append(_slot_component(slot_kind, ups0[k], self.elem_id(f"{slot_kind}_{i}")))
                                k += 1
                with gr.Accordion(d0["json_label"], open=False, elem_classes=["cxa-json"]) as json_accordion:
                    json_box = gr.Textbox(show_label=False, lines=4, placeholder=d0["json_help"],
                                          elem_id=self.elem_id("json"))
                footer = gr.Markdown(d0["footer"], elem_classes=["cxa-footer"])
        # outside the accordion: Gradio 6 only puts an accordion's content in the page once it is opened, and
        # javascript/cloud_api.js reads this box all the time
        state = gr.Textbox(_state(tab, active0 or False, model0, d0["ignored"], layout_format(m0)), visible=HIDDEN,
                           elem_id=self.elem_id("state"), elem_classes=["cxa-state"])

        generate = _generate_buttons.get(f"{tab}_generate")

        def is_on(mode_value):
            return forge.is_api_preset(mode_value) if registry else bool(mode_value)

        def is_on_now(enable_value):
            return forge.current_preset_is_api() if registry else bool(enable_value)

        def on_mode(mode_value, key):
            on = is_on(mode_value)
            _p, m = _lookup(key)
            ignored = describe(m, mtab)["ignored"] if m else []
            out = [gr.update(label=_accordion_label(on, registry), open=on) if on else
                   gr.update(label=_accordion_label(on, registry)),
                   gr.update(visible=registry and not on), gr.update(visible=registry and not on),
                   gr.update(visible=on or not registry), _state(tab, on, key, ignored, layout_format(m))]
            if generate is not None:
                out.append(gr.update(value="Generate (API)" if on else "Generate"))
            return out

        mode_outputs = [accordion, hint, use_preset, body, state] + ([generate] if generate is not None else [])

        def wire(mode_input):
            mode_input.change(on_mode, inputs=[mode_input, model], outputs=mode_outputs, queue=False,
                              show_progress=False)
            try:
                from gradio.context import Context

                if Context.root_block is not None:
                    Context.root_block.load(on_mode, inputs=[mode_input, model], outputs=mode_outputs, queue=False,
                                            show_progress=False)
            except Exception:
                pass
            if registry:
                use_preset.click(lambda: gr.update(value=forge.PRESET_NAME), outputs=[mode_input], queue=False,
                                 show_progress=False)

        if registry:
            _when_preset_box(wire)
        else:
            wire(enable)

        model_outputs = [info, mapping, footer, json_accordion, json_box, state, favorite, *slots]

        def describe_model(key, enable_value, kind_value=None):
            """Updates for model_outputs when the model is `key` (or none)."""
            p, m = _lookup(key)
            if m is None:
                if not key:  # no model: the provider on screen (on_provider saved it), not the default one
                    p = providers.get(_initial_provider(tab))
                d = dict(EMPTY_DESCRIPTION, info=_empty_note(p, kind_value or _initial_kind(tab)) + _key_note(p))
                return [d["info"], "", "", gr.update(label=d["json_label"]), gr.update(placeholder=""),
                        _state(tab, is_on_now(enable_value), None, []), gr.update(value=NO_STAR),
                        *[gr.update(visible=False) for _ in slots]]
            d = describe(m, mtab)
            return [d["info"] + _key_note(p), d["mapping"], d["footer"], gr.update(label=d["json_label"]),
                    gr.update(placeholder=d["json_help"]),
                    _state(tab, is_on_now(enable_value), key, d["ignored"], layout_format(m)),
                    gr.update(value=STAR if key in forge.favorites() else NO_STAR),
                    *[gr.update(**u) for u in updates(plan_slots(m, mtab))]]

        def on_model(key, enable_value):
            p, m = _lookup(key)
            if m is not None:
                forge.remember(**{f"cloud_api_model_{tab}": key, _model_memory(tab, p.id, output_kind(m)): key})
            return describe_model(key, enable_value)

        model.change(on_model, inputs=[model, enable], outputs=model_outputs, queue=False, show_progress=False)

        def on_provider(provider_id, current, enable_value, kind_value="image"):
            """New provider or kind: its model list, keeping the model already there when it belongs to it (a pasted
            infotext sets all three at once)."""
            kind_value = "video" if video_tab else (kind_value if kind_value in ("image", "video") else "image")
            provider_id = provider_id if provider_id in providers.PROVIDERS else providers.DEFAULT
            memory = {f"cloud_api_provider_{tab}": provider_id, f"cloud_api_kind_{tab}": kind_value}
            if kind_value == "video" and providers.get(provider_id).video:
                memory[f"cloud_api_provider_{tab}_video"] = provider_id
            forge.remember(**memory)
            options = _choices(mtab, provider_id, kind_value)
            key = _initial_model(tab, provider_id, options, current, kind_value)
            return [gr.update(choices=options, value=key, label=_model_label(tab, options, kind_value)),
                    *describe_model(key, enable_value, kind_value)]

        provider.change(on_provider, inputs=[provider, model, enable, kind], outputs=[model, *model_outputs],
                        queue=False, show_progress=False)
        if not video_tab:
            def on_kind(provider_id, current, enable_value, kind_value):
                """Image / Video: the providers of that kind; one with no videos gives way to the last video one."""
                if kind_value == "video" and not providers.get(provider_id).video:
                    provider_id = _video_provider(tab)
                return [gr.update(choices=_provider_choices(kind_value), value=provider_id),
                        *on_provider(provider_id, current, enable_value, kind_value)]

            kind.change(on_kind, inputs=[provider, model, enable, kind], outputs=[provider, model, *model_outputs],
                        queue=False, show_progress=False)

        def on_refresh(provider_id, current, enable_value, kind_value):
            p = providers.get(provider_id)
            key_value = forge.provider_key(p.id)
            if p.id == "civitai":   # no list to download: models come from the search box; show the balance
                if not key_value:
                    gr.Warning("Add your Civitai key in Settings → Cloud API first (or in CivitAI Browser Neo).")
                else:
                    try:
                        b = p.client(key_value, 30).balance()
                        gr.Info("Civitai Buzz: " + " · ".join(f"{k} {int(v):,}" for k, v in b.items()))
                    except Exception as e:
                        gr.Warning(f"Could not read the Civitai Buzz balance: {e}")
                return on_provider(provider_id, current, enable_value, kind_value)
            if p.fetch is None:
                gr.Info(f"{p.label}'s model list ships with the extension; nothing to download.")
                return on_provider(provider_id, current, enable_value, kind_value)
            if p.key_for_catalog and not key_value:
                gr.Warning(f"Add your {p.label} key in Settings → Cloud API first (and apply the settings).")
                return on_provider(provider_id, current, enable_value, kind_value)
            try:
                catalog = save_downloaded(p.id, p.fetch(key_value or None))
            except CloudError as e:
                gr.Warning(str(e))
                return on_provider(provider_id, current, enable_value, kind_value)
            except Exception as e:  # network trouble: say it, keep the old list
                forge.log(f"could not download the {p.label} model list: {e}")
                gr.Warning(f"Could not download the {p.label} model list: {e}")
                return on_provider(provider_id, current, enable_value, kind_value)
            gr.Info(f"{p.label}: {len(catalog.models)} models downloaded.")
            return on_provider(provider_id, current, enable_value, kind_value)

        refresh.click(on_refresh, inputs=[provider, model, enable, kind], outputs=[model, *model_outputs],
                      show_progress="minimal")

        def on_favorite(key, provider_id, kind_value):
            if not key:
                return gr.update(), gr.update()
            favs = forge.toggle_favorite(key)
            return (gr.update(choices=_choices(mtab, provider_id, "video" if video_tab else kind_value), value=key),
                    gr.update(value=STAR if key in favs else NO_STAR))

        favorite.click(on_favorite, inputs=[model, provider, kind], outputs=[model, favorite], queue=False,
                       show_progress=False)

        # ---- Civitai: search boxes, versions, LoRAs ----
        provider.change(lambda pid: gr.update(visible=pid == "civitai"), inputs=[provider], outputs=[civitai_box],
                        queue=False, show_progress=False)
        found_versions: dict = {}   # model key -> entries of the versions offered in the Version dropdown

        def civitai_site():
            from lib_cloud_api.providers import civitai

            return civitai.Site(forge.provider_key("civitai") or None)

        def model_choices(entries):
            """Dropdown choices: the selected-checkpoint entry, favorites, then what was just found."""
            from lib_cloud_api.providers import civitai

            catalog = civitai.remember(entries, [providers.split_key(f)[1] for f in forge.favorites()
                                                 if f.startswith("civitai:")])
            favs = set(forge.favorites())
            keep = [civitai.LOCAL] + [m["endpoint_id"] for m in catalog.models
                                      if providers.model_key("civitai", m["endpoint_id"]) in favs]
            keep += [e["air"] for e in entries]
            out, seen = [], set()
            for endpoint in keep:
                m = catalog.get(endpoint)
                key = providers.model_key("civitai", endpoint)
                if m is not None and key not in seen:
                    seen.add(key)
                    out.append((Catalog.label(m, key in favs), key))
            return out

        def on_ckpt_search(text, enable_value):
            text = (text or "").strip()
            try:
                entries = civitai_site().resolve(text, "checkpoint") if text else civitai_site().search("", "checkpoint")
            except Exception as e:
                gr.Warning(f"Civitai search failed: {e}")
                return [gr.update(), *[gr.update() for _ in model_outputs]]
            if not entries:
                gr.Info("Civitai found no checkpoint it can generate with for that (SD 1.5, SDXL, Pony, Illustrious, "
                        "NoobAI, Flux.1, Anima, Qwen).")
                return [gr.update(), *[gr.update() for _ in model_outputs]]
            options = model_choices(entries)
            key = providers.model_key("civitai", entries[0]["air"])
            return [gr.update(choices=options, value=key, label=_model_label(tab, options)),
                    *describe_model(key, enable_value)]

        chained = (_forge_controls.get(f"{mtab}_steps") is not None and _forge_controls.get(f"{mtab}_cfg_scale")
                   is not None and not video_tab)

        def on_versions(key):
            """The Version dropdown: every version of the model on screen that Civitai can generate with."""
            p, m = _lookup(key)
            if p.id != "civitai" or m is None or not (m.get("civitai") or {}).get("model_id"):
                return gr.update(choices=[], value=None)
            try:
                entries = civitai_site().versions(m["civitai"]["model_id"], "checkpoint")
            except Exception as e:
                forge.log(f"could not list the versions on Civitai: {e}")
                return gr.update(choices=[], value=None)
            found_versions[key] = entries
            choices = [(e["title"].split(" · ", 1)[-1], providers.model_key("civitai", e["air"])) for e in entries]
            return gr.update(choices=choices, value=key if key in [c[1] for c in choices] else None)

        model.change(on_versions, inputs=[model], outputs=[version], show_progress=False)
        # also when the dropdown is opened: a Civitai model already on screen when the page loaded has no list yet
        version.focus(on_versions, inputs=[model], outputs=[version], show_progress=False)
        if not chained:   # otherwise wired below, followed by the family's steps and CFG
            for trigger in (ckpt_go.click, ckpt_search.submit):
                trigger(on_ckpt_search, inputs=[ckpt_search, enable], outputs=[model, *model_outputs],
                        show_progress="minimal").then(on_versions, inputs=[model], outputs=[version],
                                                      show_progress=False)

        def on_version(chosen, current, enable_value):
            if not chosen or chosen == current:
                return [gr.update(), *[gr.update() for _ in model_outputs]]
            entries = next((v for v in found_versions.values() if any(
                providers.model_key("civitai", e["air"]) == chosen for e in v)), [])
            entry = [e for e in entries if providers.model_key("civitai", e["air"]) == chosen]
            options = model_choices(entry)
            return [gr.update(choices=options, value=chosen), *describe_model(chosen, enable_value)]

        if not chained:
            version.input(on_version, inputs=[version, model, enable], outputs=[model, *model_outputs],
                          show_progress=False)

        lora_offers: dict = {}   # AIR -> entry, for the "Add a LoRA" dropdown

        def on_lora_search(text, key):
            text = (text or "").strip()
            if not text:
                return gr.update()
            try:
                entries = civitai_site().resolve(text, "lora")
            except Exception as e:
                gr.Warning(f"Civitai search failed: {e}")
                return gr.update()
            _p, m = _lookup(key)
            ecosystem = ((m or {}).get("civitai") or {}).get("ecosystem")
            if ecosystem:   # only LoRAs of the checkpoint's family ("selected in Forge": any, checked at Generate)
                entries = [e for e in entries if e["ecosystem"] == ecosystem]
            if not entries:
                gr.Info("Civitai found no LoRA for that" + (f" in the {ecosystem} family." if ecosystem else "."))
                return gr.update(choices=[], value=None)
            lora_offers.update({e["air"]: e for e in entries})
            return gr.update(choices=[(f"{e['title']} · {e['base_model'] or e['ecosystem']}", e["air"])
                                      for e in entries], value=None)

        for trigger in (lora_go.click, lora_search.submit):
            trigger(on_lora_search, inputs=[lora_search, model], outputs=[lora_found], show_progress="minimal")

        def on_lora_pick(air, text):
            from lib_cloud_api.providers import civitai

            if not air:
                return gr.update(), gr.update()
            if air in [ref for ref, _w, _n in civitai.parse_lora_lines(text)]:
                return gr.update(), gr.update(value=None)
            entry = lora_offers.get(air, {})
            line = civitai.lora_line(air, 1.0, entry.get("title", ""))
            return gr.update(value=(text.rstrip() + "\n" if (text or "").strip() else "") + line), gr.update(value=None)

        lora_found.input(on_lora_pick, inputs=[lora_found, loras_box], outputs=[loras_box, lora_found],
                         show_progress=False)

        # A Civitai model picked by hand (search, Version, the model list) brings its family's steps and CFG: the
        # API preset leaves CFG at 1, which suits hosted models but not an SDXL checkpoint. Only when the family
        # changes, so a version of the same model keeps what was tuned, and never on a pasted infotext (.change).
        steps_slider, cfg_slider = _forge_controls.get(f"{mtab}_steps"), _forge_controls.get(f"{mtab}_cfg_scale")
        if steps_slider is not None and cfg_slider is not None and not video_tab:
            from lib_cloud_api.providers import civitai as civitai_provider

            # unknown at first: the API preset may have set CFG 1 since the page loaded, so the first model picked
            # by hand always brings its family's values
            family_on_screen = {"tab": None}

            def family_values(p, m):
                """(family, steps, CFG) for a model run with Forge's own sampling controls, else None."""
                if p.id == "civitai":
                    ecosystem = ((m or {}).get("civitai") or {}).get("ecosystem")
                    if ecosystem:   # "selected in Forge": unknown until Generate
                        family = civitai_provider.FAMILIES[ecosystem]
                        return ecosystem, family["steps"][2], family["cfg"][2]
                if p.id == "novelai" and m is not None:   # NovelAI's own defaults: 28 steps, CFG 5
                    by = {i["name"]: i for i in m.get("inputs", [])}
                    if "num_inference_steps" in by:
                        return "novelai", by["num_inference_steps"]["default"], by["guidance_scale"]["default"]
                return None

            def on_family(key):
                p, m = _lookup(key)
                found = family_values(p, m)
                if p.id not in ("civitai", "novelai"):
                    family_on_screen["tab"] = None
                if found is None or found[0] == family_on_screen["tab"]:
                    return gr.update(), gr.update()
                family_on_screen["tab"] = found[0]
                return gr.update(value=found[1]), gr.update(value=found[2])

            family_outputs = dict(fn=on_family, inputs=[model], outputs=[steps_slider, cfg_slider], queue=False,
                                  show_progress=False)
            model.input(**family_outputs)
            model.select(**family_outputs)   # also a choice made by typing and Enter, which is no input event
            for trigger in (ckpt_go.click, ckpt_search.submit):
                trigger(on_ckpt_search, inputs=[ckpt_search, enable], outputs=[model, *model_outputs],
                        show_progress="minimal").then(**family_outputs).then(
                    on_versions, inputs=[model], outputs=[version], show_progress=False)
            version.input(on_version, inputs=[version, model, enable], outputs=[model, *model_outputs],
                          show_progress=False).then(**family_outputs)
            provider.input(lambda _p: None, inputs=[provider], outputs=[], queue=False).then(
                lambda: family_on_screen.update(tab=None), queue=False)

        def pasted_key(d):
            if not d.get("Cloud model"):
                return gr.skip()
            pid = d.get("Cloud provider") if d.get("Cloud provider") in providers.PROVIDERS else providers.DEFAULT
            key = providers.model_key(pid, d["Cloud model"])
            return key if load_catalog(pid).get(d["Cloud model"]) else gr.skip()

        self.infotext_fields = [
            (provider, lambda d: d.get("Cloud provider") if d.get("Cloud provider") in providers.PROVIDERS else
             ("fal" if d.get("Cloud model") else gr.skip())),
            (model, pasted_key),
            (json_box, lambda d: d.get("Cloud options", "") if d.get("Cloud model") else gr.skip()),
        ]
        if not video_tab:
            self.infotext_fields.insert(1, (kind, lambda d: ("video" if d.get("Cloud output") == "video" else "image")
                                            if d.get("Cloud model") else gr.skip()))
        # keep these out of ui-config.json: the webui would otherwise put back, at every start, the provider, model
        # and model options that were on screen the first time (and the slots' labels change with each model)
        for component in (enable, provider, model, json_box, *slots, ckpt_search, version, lora_search, lora_found,
                          loras_box) + (() if video_tab else (kind,)):
            component.do_not_save_to_config = True
        return [enable, model, json_box, *slots, loras_box]

    def before_process(self, p, enable, key, json_text, *rest):
        slot_values, loras_text = rest[:pool_size()], (rest[pool_size()] if len(rest) > pool_size() else "") or ""
        active = forge.preset_is_api_for(p) if forge.has_preset_registry() else bool(enable)
        if not active or not key:
            return
        provider, model = _lookup(key)
        if model is None:
            return
        tab = "img2img" if self.is_img2img else "txt2img"
        plain, pictures = collect(plan_slots(model, tab), list(slot_values))
        p._cloud_api_job = forge.Job(endpoint=model["endpoint_id"], provider=provider.id, options=plain,
                                     pictures=pictures, json_text=json_text or "", stitch=forge.stitch_pictures(p),
                                     loras_text=str(loras_text))
        forge.defer_model_load(p)


def _accordion_label(active: bool, registry: bool) -> str:
    if not registry:
        return forge.TITLE
    return f"{forge.TITLE} · on (API preset)" if active else f"{forge.TITLE} · off"


def _slot_component(kind: str, update: dict, elem_id: str):
    visible = update.get("visible", False)
    label, info = update.get("label", ""), update.get("info") or None
    if kind == "dropdown":
        return gr.Dropdown(label=label, info=info, choices=update.get("choices", []), value=update.get("value"),
                           visible=visible, elem_id=elem_id, min_width=160)
    if kind == "toggle":
        return gr.Checkbox(label=label, info=info, value=bool(update.get("value")), visible=visible, elem_id=elem_id,
                           min_width=160)
    if kind == "number":
        return gr.Number(label=label, info=info, value=update.get("value"), minimum=update.get("minimum"),
                         maximum=update.get("maximum"), visible=visible, elem_id=elem_id, min_width=160)
    if kind == "text":
        return gr.Textbox(label=label, info=info, value=update.get("value") or "", lines=1, visible=visible,
                          elem_id=elem_id, min_width=160)
    return gr.Image(label=label, type="pil", sources=["upload", "clipboard"], visible=visible, elem_id=elem_id,
                    height=220, min_width=160)
