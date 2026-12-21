"""Civitai and the files on this machine: the checkpoint selected in Forge and the LoRAs named in the prompt, found on
Civitai so the cloud runs the same ones, plus the sampler, schedule and clip skip of Forge's own controls.

A file is found by the AIR a Civitai Browser download keeps next to it (<name>.api_info.json), by the version id in
<name>.json, or by its SHA256 (Forge keeps the hashes it has worked out in cache.json; a file never hashed is hashed
here once, which takes a while for a large checkpoint).
"""

from __future__ import annotations

import os

from .errors import CloudError
from .providers import civitai

_airs: dict = {}   # (path, mtime) -> entry, for this session


def log(message: str) -> None:
    print(f"[Cloud API] {message}")


def entry_for_file(path: str, hash_title: str, site: civitai.Site, kind: str) -> dict | None:
    """The Civitai entry of a local file, or None when Civitai does not know it."""
    try:
        stamp = (os.path.abspath(path), os.path.getmtime(path))
    except OSError:
        return None
    if stamp in _airs:
        return _airs[stamp]
    entry = None
    air = civitai.air_from_sidecar(path)
    if air:
        entry = {"air": air, "title": os.path.splitext(os.path.basename(path))[0],
                 "ecosystem": civitai.ecosystem_of(air), "base_model": "", "kind": kind}
    if entry is None:
        version_id = civitai.version_id_from_sidecar(path)
        if version_id:
            entry = site.version(version_id, kind)
    if entry is None:
        from modules import hashes

        log(f"looking {os.path.basename(path)} up on Civitai by its SHA256 (worked out once if Forge has not yet)")
        sha = hashes.sha256(path, hash_title)
        entry = site.by_hash(sha, kind) if sha else None
    _airs[stamp] = entry
    return entry


def selected_checkpoint(site: civitai.Site) -> dict:
    """The model dict for the checkpoint in Forge's Checkpoint dropdown."""
    from modules import sd_models, shared

    info = sd_models.get_closet_checkpoint_match(getattr(shared.opts, "sd_model_checkpoint", "") or "")
    if info is None:
        raise CloudError("Civitai: pick a checkpoint in Forge's Checkpoint dropdown, or search for one in the "
                         "Cloud API accordion.")
    entry = entry_for_file(info.filename, f"checkpoint/{info.name}", site, "checkpoint")
    if entry is None:
        raise CloudError(f"Civitai does not know {os.path.basename(info.filename)} (no download info next to it, and "
                         "its SHA256 matches no Civitai file). Search for the model in the Cloud API accordion.")
    model = civitai.model_entry(entry["air"], entry.get("title") or info.name, entry.get("base_model", ""))
    if model is None:
        raise CloudError(f"{os.path.basename(info.filename)} is a {entry.get('base_model') or entry['ecosystem']} "
                         "model; Civitai's generation runs SD 1.5, SDXL (Pony, Illustrious, NoobAI), Flux.1, Anima "
                         "and Qwen checkpoints.")
    return model


def _lora_file(name: str) -> tuple[str, str] | None:
    """(path, hash title) of the LoRA a <lora:name> tag names, through Forge's own LoRA list."""
    try:
        import networks  # Forge's built-in LoRA extension (extensions-builtin/sd_forge_lora)
    except ImportError:
        return None
    if not networks.available_networks:
        networks.list_available_networks()
    found = networks.available_network_aliases.get(name) or networks.available_networks.get(name)
    if found is None:
        return None
    return found.filename, f"lora/{found.name}"


class Setup:
    """What one cloud generation on Civitai needs beyond the mapping: the model (the selected checkpoint resolved),
    the LoRAs (box and prompt tags) and the sampler, schedule and clip skip."""

    def __init__(self, p, model: dict, loras_text: str, key: str):
        self.site = civitai.Site(key)
        self.notes: list[str] = []
        self.model = selected_checkpoint(self.site) if civitai.is_local(model) else model
        self.ecosystem = self.model["civitai"]["ecosystem"]
        self.extra = {}
        sampler = civitai.sampler_for(getattr(p, "sampler_name", ""))
        if sampler:
            self.extra["sampleMethod"] = sampler
        elif getattr(p, "sampler_name", ""):
            self.notes.append(f"Civitai has no {p.sampler_name} sampler; the model's default was used")
        schedule = civitai.schedule_for(getattr(p, "scheduler", ""))
        if schedule:
            self.extra["schedule"] = schedule
        if civitai.FAMILIES[self.ecosystem]["clip_skip"]:
            from modules.shared import opts

            self.extra["clipSkip"] = int(getattr(p, "clip_skip", None) or getattr(opts, "CLIP_stop_at_last_layers", 1))
        self.box_loras = {}
        for ref, weight, _note in civitai.parse_lora_lines(loras_text):
            entry = self._lookup(ref)
            if entry is None:
                raise CloudError(f"Civitai: no LoRA found for “{ref}” (LoRA box).")
            self._add(self.box_loras, entry, weight, ref)
        self._tag_cache: dict = {}

    def _lookup(self, ref: str) -> dict | None:
        if ref.startswith("urn:air:"):
            return {"air": ref, "ecosystem": civitai.ecosystem_of(ref), "title": ref}
        found = self.site.resolve(ref, "lora")
        return found[0] if found else None

    def _add(self, out: dict, entry: dict, weight: float, label: str) -> None:
        if entry["ecosystem"] != self.ecosystem:
            self.notes.append(f"LoRA {entry.get('title') or label} ({entry['ecosystem']}) does not match the "
                              f"checkpoint ({self.ecosystem}): left out")
            return
        if entry["air"] in out and out[entry["air"]] != weight:
            self.notes.append(f"LoRA {entry.get('title') or label} is named twice; weight {weight:g} used")
        out[entry["air"]] = weight

    def prompt_loras(self, prompt: str) -> tuple[str, dict]:
        """(prompt without <lora:...> tags, {AIR: weight}) for one prompt: the box's LoRAs and the prompt's."""
        clean, tags = civitai.split_lora_tags(prompt)
        loras = dict(self.box_loras)
        for name, weight in tags:
            if name not in self._tag_cache:
                found = _lora_file(name)
                self._tag_cache[name] = (entry_for_file(found[0], found[1], self.site, "lora") if found else None)
                if self._tag_cache[name] is None:
                    self.notes.append(f"LoRA {name}: not found on Civitai, left out" if found else
                                      f"LoRA {name}: not in Forge's LoRA list, left out")
            entry = self._tag_cache[name]
            if entry:
                self._add(loras, entry, weight, name)
        return clean, loras
