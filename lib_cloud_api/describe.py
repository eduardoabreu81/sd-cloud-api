"""What the accordion says about a model: who makes it, its price, which Forge controls it uses and which it ignores.
Pure, so it is tested without Gradio."""

from __future__ import annotations

from .mapping import assign_pictures, inputs_by_name, plan_slots
from .pricing import parse_pricing, parse_video_pricing

# Forge controls the page dims when the model ignores them: key -> label (the keys are used by javascript/)
IGNORABLE = {"steps": "Sampling steps", "cfg": "CFG Scale", "neg": "Negative prompt", "denoise": "Denoising strength"}
SOURCE_LABEL = {"init": "img2img picture", "extra": "ImageStitch gallery", "mask": "Inpaint mask"}


def ignored_keys(model: dict, tab: str) -> list[str]:
    by = inputs_by_name(model)
    out = []
    if "num_inference_steps" not in by:
        out.append("steps")
    if "guidance_scale" not in by:
        out.append("cfg")
    if "negative_prompt" not in by:
        out.append("neg")
    if tab == "img2img" and "strength" not in by:
        out.append("denoise")
    return out


def uses(model: dict, tab: str) -> list[tuple[str, str]]:
    """(Forge control, what it becomes), in the order the controls sit on the page."""
    by = inputs_by_name(model)
    out = [("Prompt", "prompt")] if "prompt" in by else []
    if "negative_prompt" in by:
        out.append(("Negative prompt", "negative_prompt"))
    size = []
    if "width" in by and "height" in by:
        size.append("width and height")
    if "image_size" in by:
        exact = by["image_size"].get("has_custom_size") or not by["image_size"].get("enum")
        size.append("image_size (exact size)" if exact else "image_size (closest preset)")
    if "aspect_ratio" in by and by["aspect_ratio"].get("enum"):
        size.append("aspect_ratio (closest)")
    if "resolution" in by and by["resolution"].get("enum"):
        size.append("resolution (smallest that fits)")
    if size:
        out.append(("Width × Height", " + ".join(size)))
    if "num_images" in by:
        out.append(("Batch size", f"num_images (up to {by['num_images'].get('max') or 1} per request)"))
    else:
        out.append(("Batch size", "one request per picture"))
    if "seed" in by:
        out.append(("Seed", "seed"))
    if "num_inference_steps" in by:
        out.append(("Sampling steps", "num_inference_steps"))
    if "guidance_scale" in by:
        out.append(("CFG Scale", "guidance_scale"))
    if tab == "img2img" and "strength" in by:
        out.append(("Denoising strength", "strength"))
    for field, sources in assign_pictures(model, tab).items():
        out.append((" + ".join(SOURCE_LABEL[s] for s in sources), field))
    if model.get("price", {}).get("kind") == "anlas":   # NovelAI: Forge's sampler and schedule, A1111 weights
        out += [("Sampling method", "sampler"), ("Schedule type", "noise_schedule"),
                ("(tag:1.2) weights", "NovelAI weights")]
    if "civitai" in model:   # Civitai runs the checkpoint with Forge's own sampler, schedule, clip skip and LoRAs
        from .providers.civitai import FAMILIES

        family = FAMILIES.get(model["civitai"].get("ecosystem") or "", {})
        out += [("Sampling method", "sampleMethod"), ("Schedule type", "schedule")]
        out += [("Clip skip", "clipSkip")] if family.get("clip_skip") else []
        out += [("`<lora:…>` tags", "loras")]
    return out


def price_text(model: dict) -> str:
    note = " ".join(str(model.get("pricing") or "").split())
    if not note:
        return "Price: not listed, see the provider's model page"
    shown = note if len(note) <= 220 else note[:219].rstrip() + "…"
    reader = parse_video_pricing if model.get("output") == "video" else parse_pricing
    readable = model["price"] if "price" in model else reader(note)
    said = any(words in note.lower() for words in ("no estimate", "no per-image price"))
    return f"Price: {shown}" + ("" if readable or said else " (no estimate)")


def describe(model: dict, tab: str) -> dict:
    """Markdown for the accordion and the facts the page script needs."""
    plan = plan_slots(model, tab)
    lab = f"{model['lab']} · " if model.get("lab") else ""
    info = f"{lab}{price_text(model)}  \n`{model['endpoint_id']}`"
    used = " · ".join(f"**{control}** → {field}" for control, field in uses(model, tab))
    ignored = ignored_keys(model, tab)
    hosted = [] if "civitai" in model or model.get("uses_forge_sampler") else ["Sampling method", "Schedule type"]
    ignored_text = ", ".join(hosted + [IGNORABLE[k] for k in ignored]) or "nothing"
    mapping = f"Uses from Forge: {used}  \nIgnored: {ignored_text}"
    notes = []
    if plan.settings_fields:
        notes.append("Set in Settings → Cloud API: " + ", ".join(f"`{f}`" for f in plan.settings_fields))
    if plan.unsupported_media:
        notes.append("Not offered here: " + ", ".join(f"`{f}`" for f in plan.unsupported_media))
    if not plan.slots:
        notes.insert(0, "Nothing else to set: Forge's own controls cover this model.")
    json_label = "Advanced JSON" + (f" · {len(plan.json_fields)} field" + ("s" if len(plan.json_fields) > 1 else "")
                                    if plan.json_fields else "")
    json_help = ("Only here: " + ", ".join(plan.json_fields) + ". Any key also overrides a field above."
                 if plan.json_fields else "Any key here overrides a field above, e.g. {\"seed\": 42}.")
    return {"info": info, "mapping": mapping, "footer": "  \n".join(notes), "ignored": ignored,
            "json_label": json_label, "json_help": json_help}
