"""The fixed pool of interface slots, filled from a model's slot plan. Pure: returns plain dicts that the script turns
into gr.update(), so the logic is tested without Gradio.

Gradio needs every component to exist when the interface is built, and a script's arguments are fixed from then on,
so the accordion holds a fixed pool: POOL[kind] components of each kind, in ORDER. Changing the model re-labels and
shows the ones it uses and hides the rest.
"""

from __future__ import annotations

import re

from .mapping import DEFAULT_CHOICE, SlotPlan

POOL = {"dropdown": 6, "toggle": 6, "number": 6, "text": 3, "picture": 3}
ORDER = ("dropdown", "toggle", "number", "text", "picture")


def pool_size() -> int:
    return sum(POOL.values())


def by_kind(plan: SlotPlan) -> dict:
    out = {kind: [] for kind in ORDER}
    for slot in plan.slots:
        if len(out[slot.kind]) < POOL[slot.kind]:
            out[slot.kind].append(slot)
    return out


def _hidden(kind: str) -> dict:
    blank = {"dropdown": None, "toggle": False, "number": None, "text": "", "picture": None}[kind]
    update = {"visible": False, "value": blank}
    if kind == "dropdown":
        update["choices"] = []
    return update


def _shown(slot) -> dict:
    info = short_info(slot.info)
    label = slot.label + (" (required)" if slot.required else "")
    update = {"visible": True, "label": label, "info": info}
    if slot.kind == "dropdown":
        update.update(choices=list(slot.choices), value=slot.default)
    elif slot.kind == "toggle":
        update["value"] = bool(slot.default)
    elif slot.kind == "number":
        update.update(value=slot.default, minimum=slot.minimum, maximum=slot.maximum)
        if slot.minimum is not None and slot.maximum is not None:
            update["info"] = (info + " " if info else "") + f"({_num(slot.minimum)} to {_num(slot.maximum)})"
    elif slot.kind == "text":
        update["value"] = slot.default or ""
    elif slot.kind == "picture":
        update["value"] = None
        del update["info"]  # gr.Image has no info text
    return update


INFO_LIMIT = 100


def short_info(text: str) -> str:
    """As many whole sentences of a field's description as fit in INFO_LIMIT characters (the first one cut short
    if it alone is longer): the models' own descriptions run to several lines, which pushes each control to a
    different height in the row."""
    text = " ".join(str(text or "").split())
    if len(text) <= INFO_LIMIT:
        return text
    out = ""
    for sentence in re.split(r"(?<=[.;!?])\s+", text):
        if len(out) + len(sentence) + 1 > INFO_LIMIT:
            break
        out = f"{out} {sentence}".strip()
    if len(out) < INFO_LIMIT // 2:  # nothing, or a sentence too short to say much ("Generation mode."): cut mid-way
        out = text[:INFO_LIMIT - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return out.rstrip(";")


def _num(v) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def updates(plan: SlotPlan) -> list[dict]:
    """One update per pool component, in ORDER: the model's slots shown and labelled, the rest hidden and cleared."""
    assigned = by_kind(plan)
    out = []
    for kind in ORDER:
        slots = assigned[kind]
        out += [_shown(slots[i]) if i < len(slots) else _hidden(kind) for i in range(POOL[kind])]
    return out


def collect(plan: SlotPlan, values: list) -> tuple[dict, dict]:
    """(field -> value for the plain slots, field -> picture for the picture slots), from the pool's values in ORDER."""
    if len(values) != pool_size():
        raise ValueError(f"expected {pool_size()} slot values, got {len(values)}")
    assigned = by_kind(plan)
    plain, pictures, i = {}, {}, 0
    for kind in ORDER:
        for j in range(POOL[kind]):
            if j < len(assigned[kind]):
                slot = assigned[kind][j]
                if kind == "picture":
                    if values[i] is not None and values[i] != "":
                        pictures[slot.name] = values[i]
                elif kind == "dropdown" and slot.choices and values[i] not in slot.choices:
                    pass  # not one of this model's choices: an HTTP API call that left the slot out gets the value
                    # of whatever model was on screen when the interface was built
                elif values[i] is not None and values[i] != DEFAULT_CHOICE:
                    plain[slot.name] = values[i]
            i += 1
    return plain, pictures
