"""Cloud API: generate with hosted models (fal.ai) from the txt2img and img2img tabs.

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

from lib_cloud_api import forge  # noqa: E402
from lib_cloud_api.catalog import Catalog, load_catalog  # noqa: E402
from lib_cloud_api.describe import describe  # noqa: E402
from lib_cloud_api.mapping import plan_slots  # noqa: E402
from lib_cloud_api.slots_ui import ORDER, POOL, collect, updates  # noqa: E402

# Gradio 6 takes a component out of the page with visible=False; "hidden" keeps it there, out of sight
HIDDEN = "hidden" if int(gr.__version__.split(".")[0]) >= 6 else False
STAR, NO_STAR = "★", "☆"
LOCKED_HINT = "Switch the **UI Preset** to **API** to generate with hosted models. Any other preset generates locally."

_generate_buttons = {}


_preset_box = []         # Forge Neo's UI Preset dropdown, once created
_preset_wiring = []      # accordion wiring that waits for it: Forge builds it after the tabs' scripts


def _grab_components(component, **kwargs):
    elem_id = kwargs.get("elem_id")
    if elem_id in ("txt2img_generate", "img2img_generate"):
        _generate_buttons[elem_id] = component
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
script_callbacks.on_app_started(lambda _demo, app: forge.add_routes(app))
forge.install_hooks()


def _choices(tab: str) -> list:
    favs = set(forge.favorites())
    return [(Catalog.label(m, m["endpoint_id"] in favs), m["endpoint_id"]) for m in load_catalog().models_for(tab, favs)]


def _initial_model(tab: str, choices: list) -> str:
    saved = shared.opts.data.get(f"cloud_api_model_{tab}")
    ids = [value for _, value in choices]
    return saved if saved in ids else (ids[0] if ids else None)


def _state(tab: str, active: bool, endpoint: str, ignored: list) -> str:
    return json.dumps({"tab": tab, "active": bool(active), "endpoint": endpoint or "", "ignored": ignored if active else []})


class CloudApiScript(scripts.Script):
    def title(self):
        return forge.TITLE

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        from modules.ui_components import ToolButton

        tab = "img2img" if is_img2img else "txt2img"
        registry = forge.has_preset_registry()
        active0 = forge.current_preset_is_api() if registry else False
        choices = _choices(tab)
        model0 = _initial_model(tab, choices)
        catalog = load_catalog()
        m0 = catalog.get(model0) if model0 else None
        d0 = describe(m0, tab) if m0 else {"info": "", "mapping": "", "footer": "", "ignored": [],
                                            "json_label": "Advanced JSON", "json_help": ""}
        ups0 = updates(plan_slots(m0, tab)) if m0 else [{"visible": False} for _ in range(sum(POOL.values()))]

        with gr.Accordion(label=_accordion_label(active0, registry), open=active0, elem_id=self.elem_id("accordion"),
                          elem_classes=["cxa-accordion"]) as accordion:
            enable = gr.Checkbox(label="Enable cloud generation", value=False, visible=not registry,
                                 elem_id=self.elem_id("enable"))
            hint = gr.Markdown(LOCKED_HINT, visible=registry and not active0, elem_classes=["cxa-hint"])
            use_preset = gr.Button("Use the API preset", visible=registry and not active0, size="sm",
                                   elem_classes=["cxa-use-preset"])
            with gr.Group(visible=active0 or not registry, elem_classes=["cxa-body"]) as body:
                with gr.Row(equal_height=True):
                    gr.Dropdown(label="Provider", choices=["fal"], value="fal", interactive=False, scale=1,
                                min_width=120)
                    model = gr.Dropdown(label=f"Model · {len(choices)} for {tab}", choices=choices, value=model0,
                                        scale=5, elem_id=self.elem_id("model"))
                    favorite = ToolButton(STAR if model0 in forge.favorites() else NO_STAR,
                                          elem_id=self.elem_id("favorite"), tooltip="Favorite: show it first")
                info = gr.Markdown(d0["info"], elem_classes=["cxa-info"])
                mapping = gr.Markdown(d0["mapping"], elem_classes=["cxa-mapping"])
                slots = []
                with gr.Group(elem_classes=["cxa-options"]):
                    gr.Markdown("**Model options**", elem_classes=["cxa-options-title"])
                    k = 0
                    for kind in ORDER:
                        with gr.Row(elem_classes=["cxa-slot-row", f"cxa-slots-{kind}"]):
                            for i in range(POOL[kind]):
                                slots.append(_slot_component(kind, ups0[k], self.elem_id(f"{kind}_{i}")))
                                k += 1
                with gr.Accordion(d0["json_label"], open=False, elem_classes=["cxa-json"]) as json_accordion:
                    json_box = gr.Textbox(show_label=False, lines=4, placeholder=d0["json_help"],
                                          elem_id=self.elem_id("json"))
                footer = gr.Markdown(d0["footer"], elem_classes=["cxa-footer"])
        # outside the accordion: Gradio 6 only puts an accordion's content in the page once it is opened, and
        # javascript/cloud_api.js reads this box all the time
        state = gr.Textbox(_state(tab, active0 or False, model0, d0["ignored"]), visible=HIDDEN,
                           elem_id=self.elem_id("state"), elem_classes=["cxa-state"])

        generate = _generate_buttons.get(f"{tab}_generate")

        def is_on(mode_value):
            return forge.is_api_preset(mode_value) if registry else bool(mode_value)

        def is_on_now(enable_value):
            return forge.current_preset_is_api() if registry else bool(enable_value)

        def on_mode(mode_value, endpoint):
            on = is_on(mode_value)
            m = load_catalog().get(endpoint) if endpoint else None
            ignored = describe(m, tab)["ignored"] if m else []
            out = [gr.update(label=_accordion_label(on, registry), open=on) if on else
                   gr.update(label=_accordion_label(on, registry)),
                   gr.update(visible=registry and not on), gr.update(visible=registry and not on),
                   gr.update(visible=on or not registry), _state(tab, on, endpoint, ignored)]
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

        def on_model(endpoint, enable_value):
            m = load_catalog().get(endpoint) if endpoint else None
            if m is None:
                return [gr.update()] * (7 + len(slots))
            shared.opts.data[f"cloud_api_model_{tab}"] = endpoint
            d = describe(m, tab)
            return [d["info"], d["mapping"], d["footer"], gr.update(label=d["json_label"]),
                    gr.update(placeholder=d["json_help"]), _state(tab, is_on_now(enable_value), endpoint, d["ignored"]),
                    gr.update(value=STAR if endpoint in forge.favorites() else NO_STAR),
                    *[gr.update(**u) for u in updates(plan_slots(m, tab))]]

        model.change(on_model, inputs=[model, enable],
                     outputs=[info, mapping, footer, json_accordion, json_box, state, favorite, *slots],
                     queue=False, show_progress=False)

        def on_favorite(endpoint):
            if not endpoint:
                return gr.update(), gr.update()
            favs = forge.toggle_favorite(endpoint)
            return gr.update(choices=_choices(tab), value=endpoint), gr.update(value=STAR if endpoint in favs else NO_STAR)

        favorite.click(on_favorite, inputs=[model], outputs=[model, favorite], queue=False, show_progress=False)

        valid = {value for _, value in choices}
        self.infotext_fields = [
            (model, lambda d: d.get("Cloud model") if d.get("Cloud model") in valid else gr.skip()),
            (json_box, lambda d: d.get("Cloud options", "") if d.get("Cloud model") else gr.skip()),
        ]
        return [enable, model, json_box, *slots]

    def before_process(self, p, enable, endpoint, json_text, *slot_values):
        active = forge.current_preset_is_api() if forge.has_preset_registry() else bool(enable)
        if not active or not endpoint:
            return
        model = load_catalog().get(endpoint)
        if model is None:
            return
        tab = "img2img" if self.is_img2img else "txt2img"
        plain, pictures = collect(plan_slots(model, tab), list(slot_values))
        p._cloud_api_job = forge.Job(endpoint=endpoint, options=plain, pictures=pictures, json_text=json_text or "",
                                     stitch=forge.stitch_pictures(p))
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
