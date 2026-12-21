"""The fixed pool of interface slots, filled from a model's slot plan. Pure: returns plain dicts that the script turns
into gr.update(), so the logic is tested without Gradio.

Gradio needs every component to exist when the interface is built, and a script's arguments are fixed from then on,
so the accordion holds a fixed pool: POOL[kind] components of each kind, in ORDER. Changing the model re-labels and
shows the ones it uses and hides the rest.
"""

from __future__ import annotations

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
    info = slot.info if len(slot.info) <= 160 else slot.info[:159].rstrip() + "…"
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
                    if values[i] is not None:
                        pictures[slot.name] = values[i]
                elif values[i] is not None and values[i] != DEFAULT_CHOICE:
                    plain[slot.name] = values[i]
            i += 1
    return plain, pictures
