"""Civitai: the community's checkpoints and LoRAs, run by Civitai's generation service and paid in Buzz.

Unlike the other providers there is no fixed model list: millions of checkpoints can be run, each named by an AIR
(urn:air:sdxl:checkpoint:civitai:1025051@2728617). The accordion finds them with a search box (a name, or a pasted
link, AIR or id) and keeps the ones used and favorited in cache/civitai_catalog.json; "local" stands for the
checkpoint selected in Forge, resolved at Generate from its Civitai Browser sidecar or its SHA256.

Generation (checked 21-12-2026 against the live API with whatif): POST /v2/consumer/workflows with one imageGen step
(engine "sdcpp"), poll GET /v2/consumer/workflows/{id}, cancel with DELETE. ?whatif=true prices a workflow in Buzz
without running it. Blue Buzz (earned on the site) pays for safe-for-work pictures only; a mature picture made with
it is withheld (upgradeMode "manual"). Yellow Buzz pays for mature pictures too.
Docs: https://developer.civitai.com/orchestration/guide/getting-started and the imageGen OpenAPI document.
"""

from __future__ import annotations

import json
import os
import re
import time
from urllib.parse import parse_qs, urlencode, urlparse

from .. import http
from ..errors import CloudError, Interrupted
from .base import Provider, Result, wire_args

API = "https://orchestration.civitai.com"
SITE = "https://civitai.com/api/v1"
BUZZ_URL = "https://civitai.com/api/trpc/buzz.getBuzzAccount"
LABEL = "Civitai"
LOCAL = "local"   # the endpoint id of "the checkpoint selected in Forge"
TAG = "sd-cloud-api"

# The families the sdcpp engine runs (it answers "Must be one of: qwen, zImage, anima, sd1, sdxl, flux1, flux2Dev,
# flux2Klein"), keyed by the AIR's ecosystem. model_field: where the checkpoint's AIR goes (flux1, anima and qwen
# take it as diffusionModel even when the AIR says "checkpoint").
FAMILIES = {
    "sd1": {"label": "SD 1.5", "model_field": "checkpointModel", "size": (64, 2048, 512), "multiple": 16,
            "steps": (1, 150, 20), "cfg": (0.0, 30.0, 7.0), "quantity": 12, "clip_skip": True},
    # SDXL always reads CLIP's penultimate layer (the webui ignores clip skip for it); sending Forge's clip skip 1
    # made Civitai return noise (21-12-2026), so it is left to Civitai
    "sdxl": {"label": "SDXL", "model_field": "checkpointModel", "size": (64, 2048, 1024), "multiple": 16,
             "steps": (1, 150, 20), "cfg": (0.0, 30.0, 7.0), "quantity": 12, "clip_skip": False},
    "flux1": {"label": "Flux.1", "model_field": "diffusionModel", "size": (832, 1216, 1024), "multiple": 16,
              "steps": (4, 50, 28), "cfg": (1.0, 20.0, 3.5), "quantity": 4, "clip_skip": False},
    "anima": {"label": "Anima", "model_field": "diffusionModel", "size": (64, 2048, 1024), "multiple": 16,
              "steps": (1, 150, 20), "cfg": (0.0, 30.0, 4.0), "quantity": 12, "clip_skip": False},
    "qwen": {"label": "Qwen", "model_field": "diffusionModel", "size": (64, 2048, 1024), "multiple": 8,
             "steps": (1, 150, 20), "cfg": (0.0, 30.0, 2.5), "quantity": 12, "clip_skip": False},
}
# Civitai's base model names (GET /api/v1/enums) -> the ecosystem their AIRs carry (checked on real versions:
# Pony, Illustrious and NoobAI checkpoints are "sdxl").
BASE_MODELS = {
    "SD 1.4": "sd1", "SD 1.5": "sd1", "SD 1.5 LCM": "sd1", "SD 1.5 Hyper": "sd1",
    "SDXL 1.0": "sdxl", "SDXL Lightning": "sdxl", "SDXL Hyper": "sdxl", "Pony": "sdxl", "Illustrious": "sdxl",
    "NoobAI": "sdxl",
    "Flux.1 D": "flux1", "Flux.1 S": "flux1", "Flux.1 Krea": "flux1",
    "Anima": "anima", "Qwen": "qwen",
}
SEARCH_BASE_MODELS = tuple(BASE_MODELS)

# Forge's sampler and schedule names -> the sdcpp engine's (SdCppSampleMethod, SdCppSchedule in the OpenAPI)
SAMPLERS = {"euler a": "euler_a", "euler": "euler", "heun": "heun", "dpm2": "dpm2", "dpm++ 2s a": "dpm++2s_a",
            "dpm++ 2m": "dpm++2m", "lcm": "lcm", "ddim": "ddim_trailing", "res multistep": "res_multistep",
            "er sde": "er_sde", "ipndm": "ipndm", "ipndm_v": "ipndm_v", "tcd": "tcd"}
SCHEDULES = {"karras": "karras", "exponential": "exponential", "simple": "simple", "normal": "discrete",
             "uniform": "discrete", "sgm uniform": "sgm_uniform", "kl optimal": "kl_optimal",
             "align your steps": "ays", "bong tangent": "bong_tangent"}

RUNNING = {"unassigned", "preparing", "scheduled", "processing"}
POLL = (2, 5, 10, 15, 30)
CURRENCY_LABELS = {"blue": "blue", "yellow": "yellow", "green": "green"}
HINTS = {402: "Civitai: not enough Buzz for this request (402). {detail}",
         403: "Civitai refused the request (403): {detail}"}


# ---- names and references ----

def ecosystem_of(air: str) -> str:
    """'urn:air:sdxl:checkpoint:civitai:1@2' -> 'sdxl'."""
    parts = str(air or "").split(":")
    return parts[2] if len(parts) > 3 and parts[0] == "urn" and parts[1] == "air" else ""


def build_air(ecosystem: str, kind: str, model_id, version_id) -> str:
    return f"urn:air:{ecosystem}:{kind}:civitai:{int(model_id)}@{int(version_id)}"


def parse_ref(text: str) -> tuple[str, object]:
    """What a search box holds: ("air", urn), ("version", id), ("model", id), ("model_version", (model, version))
    or ("query", words). Links from civitai.com, .red and .green are read for their model and version ids."""
    text = str(text or "").strip()
    if text.startswith("urn:air:"):
        return "air", text
    if re.fullmatch(r"\d+@\d+", text):
        model_id, version_id = text.split("@")
        return "model_version", (int(model_id), int(version_id))
    if re.fullmatch(r"\d+", text):
        return "model", int(text)
    if re.match(r"(https?://)?(www\.)?civitai\.(com|red|green)/", text, re.I):
        url = urlparse(text if "://" in text else "https://" + text)
        version = parse_qs(url.query).get("modelVersionId", [None])[0]
        match = re.search(r"/models/(\d+)", url.path)
        download = re.search(r"/api/download/models/(\d+)", url.path)
        if download:
            return "version", int(download.group(1))
        if match and version and version.isdigit():
            return "model_version", (int(match.group(1)), int(version))
        if match:
            return "model", int(match.group(1))
    return "query", text


LORA_LINE = re.compile(r"^\s*(?P<ref>\S+?)(?::(?P<weight>-?\d+(?:\.\d+)?))?\s*(?:#\s*(?P<note>.*))?$")


def parse_lora_lines(text: str) -> list[tuple[str, float, str]]:
    """The LoRA box: one LoRA per line, '<AIR, link or model@version>:<weight>  # a note'. Blank lines and lines
    that are only a comment are skipped. Weight 1 when it is left out."""
    out = []
    for line in str(text or "").splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        match = LORA_LINE.match(line)
        if not match:
            continue
        weight = float(match.group("weight")) if match.group("weight") else 1.0
        out.append((match.group("ref"), weight, (match.group("note") or "").strip()))
    return out


def lora_line(air: str, weight: float, note: str = "") -> str:
    return f"{air}:{weight:g}" + (f"  # {note}" if note else "")


LORA_TAG = re.compile(r"<lora:([^:>]+)(?::([-+]?\d*\.?\d+))?(?::[^>]*)?>", re.I)


def split_lora_tags(prompt: str) -> tuple[str, list[tuple[str, float]]]:
    """Forge's <lora:name:weight> tags taken out of a prompt: (clean prompt, [(name, weight)])."""
    found = [(m.group(1).strip(), float(m.group(2)) if m.group(2) else 1.0) for m in LORA_TAG.finditer(prompt or "")]
    clean = LORA_TAG.sub("", prompt or "")
    clean = re.sub(r",(\s*,)+", ",", re.sub(r"\s+,", ",", clean))   # "a, <tag>, b" -> "a, b"
    clean = re.sub(r"[ \t]{2,}", " ", clean).strip(" ,\n")
    return clean, found


def sampler_for(name: str | None) -> str | None:
    return SAMPLERS.get(str(name or "").strip().lower())


def schedule_for(name: str | None) -> str | None:
    return SCHEDULES.get(str(name or "").strip().lower())


def air_from_sidecar(path: str) -> str | None:
    """The AIR a Civitai Browser download keeps next to the file: <name>.api_info.json holds it; <name>.json holds
    the model and version ids it can be built from (with the base model)."""
    stem = os.path.splitext(path)[0]
    try:
        with open(stem + ".api_info.json", encoding="utf-8") as handle:
            info = json.load(handle)
        if str(info.get("air", "")).startswith("urn:air:"):
            return info["air"]
    except (OSError, ValueError):
        pass
    return None


def version_id_from_sidecar(path: str) -> int | None:
    stem = os.path.splitext(path)[0]
    for name in (stem + ".json", stem + ".api_info.json"):
        try:
            with open(name, encoding="utf-8") as handle:
                info = json.load(handle)
        except (OSError, ValueError):
            continue
        value = info.get("modelVersionId") or (info.get("id") if name.endswith(".api_info.json") else None)
        if isinstance(value, int) or (isinstance(value, str) and value.isdigit()):
            return int(value)
    return None


# ---- normalized models ----

def _inputs(family: dict) -> list[dict]:
    lo, hi, size = family["size"]
    s_lo, s_hi, steps = family["steps"]
    c_lo, c_hi, cfg = family["cfg"]
    return [
        {"name": "prompt", "type": "string", "required": True},
        {"name": "negative_prompt", "type": "string", "wire": "negativePrompt"},
        {"name": "width", "type": "integer", "min": lo, "max": hi, "default": size},
        {"name": "height", "type": "integer", "min": lo, "max": hi, "default": size},
        {"name": "num_inference_steps", "type": "integer", "min": s_lo, "max": s_hi, "default": steps, "wire": "steps"},
        {"name": "guidance_scale", "type": "number", "min": c_lo, "max": c_hi, "default": cfg, "wire": "cfgScale"},
        {"name": "seed", "type": "integer", "min": 0, "max": 4294967295},
        {"name": "num_images", "type": "integer", "min": 1, "max": family["quantity"], "default": 1,
         "wire": "quantity"},
        {"name": "strength", "type": "number", "min": 0.0, "max": 1.0, "default": 0.7},
        {"name": "image_url", "type": "string", "media_kind": "image", "wire": "image"},
        {"name": "output_format", "type": "enum", "enum": ["jpeg", "png"], "default": "jpeg", "wire": "outputFormat"},
    ]


PRICE_TEXT = "Priced in Buzz by Civitai at Generate"


def model_entry(air: str, title: str, base_model: str = "", note: str = "", model_id=None) -> dict | None:
    """A normalized model for one checkpoint version, or None for a family this engine does not run."""
    ecosystem = ecosystem_of(air)
    family = FAMILIES.get(ecosystem)
    if family is None:
        return None
    if model_id is None:
        ids = re.search(r":(\d+)@\d+", air)
        model_id = int(ids.group(1)) if ids else None
    return {"endpoint_id": air, "title": title, "lab": base_model or family["label"], "category": "text-to-image",
            "tabs": ["txt2img", "img2img"], "description": note, "inputs": _inputs(family), "pricing": PRICE_TEXT,
            "price": {"kind": "buzz"},
            "civitai": {"ecosystem": ecosystem, "model_field": family["model_field"], "model_id": model_id}}


def local_entry() -> dict:
    """The checkpoint selected in Forge, whatever its family (resolved at Generate)."""
    model = model_entry("urn:air:sdxl:checkpoint:civitai:0@0", "Checkpoint selected in Forge", "Same as local",
                        "The checkpoint in Forge's Checkpoint dropdown, found on Civitai by its download info or its "
                        "SHA256.")
    model.update(endpoint_id=LOCAL, featured=True, civitai={"local": True})
    for inp in model["inputs"]:   # the family's own limits apply once the checkpoint is known
        inp.pop("min", None) if inp["name"] in ("width", "height", "num_inference_steps", "guidance_scale") else None
        inp.pop("max", None) if inp["name"] in ("width", "height", "num_inference_steps", "guidance_scale") else None
    return model


def is_local(model: dict | None) -> bool:
    return bool(model and (model.get("civitai") or {}).get("local"))


def entry_from_version(version: dict, model: dict | None = None, kind: str = "checkpoint") -> dict | None:
    """A search or lookup answer -> {air, title, ecosystem, base_model, kind, model_id, version_id, nsfw} or None
    when the family is not one Civitai's engine runs (or the AIR cannot be made)."""
    model = model or version.get("model") or {}
    base = version.get("baseModel") or ""
    air = version.get("air")
    model_id = version.get("modelId") or model.get("id")
    if not air:
        ecosystem = BASE_MODELS.get(base)
        if not ecosystem or not model_id or not version.get("id"):
            return None
        air = build_air(ecosystem, "lora" if kind == "lora" else "checkpoint", model_id, version["id"])
    ecosystem = ecosystem_of(air)
    if ecosystem not in FAMILIES:
        return None
    name = model.get("name") or version.get("modelName") or "Civitai model"
    vname = version.get("name") or version.get("versionName") or ""
    return {"air": air, "title": f"{name} · {vname}" if vname else name, "ecosystem": ecosystem,
            "base_model": base, "kind": kind, "model_id": model_id, "version_id": version.get("id"),
            "nsfw": bool(model.get("nsfw"))}


def catalog_doc(entries: list[dict], keep: list[dict] = ()) -> dict:
    """The stored list: "local" first, then the models kept from before (favorites, recent), then new ones."""
    models, seen = [local_entry()], {LOCAL}
    for item in list(keep) + [model_entry(e["air"], e["title"], e.get("base_model", ""), model_id=e.get("model_id"))
                              for e in entries]:
        if item and item["endpoint_id"] not in seen:
            seen.add(item["endpoint_id"])
            models.append(item)
    return {"version": 1, "provider": "civitai", "built_at": http.utc_now(), "source": "searches",
            "model_count": len(models), "models": models}


# ---- the public site API: search, versions, hashes ----

class Site:
    def __init__(self, key: str | None = None, session=None):
        self.session = session or http.session()
        self.root = http.base_url("civitai_site", SITE)
        self.headers = {"User-Agent": http.USER_AGENT}
        if key:
            self.headers["Authorization"] = f"Bearer {key.strip()}"

    def _get(self, path: str, what: str):
        r = self.session.get(f"{self.root}{path}", headers=self.headers, timeout=60)
        if getattr(r, "status_code", 200) == 404:
            return None
        return http.check(r, LABEL, what).json()

    def search(self, query: str, kind: str = "checkpoint", limit: int = 20, nsfw: bool = False) -> list[dict]:
        params = {"types": "LORA" if kind == "lora" else "Checkpoint", "supportsGeneration": "true",
                  "limit": limit, "nsfw": "true" if nsfw else "false",
                  "baseModels": list(SEARCH_BASE_MODELS)}   # repeated: a comma list finds nothing
        if query:
            params["query"] = query
        else:
            params["sort"] = "Most Downloaded"
        body = self._get("/models?" + urlencode(params, doseq=True), "search its models") or {}
        out = []
        for item in body.get("items") or []:
            versions = [v for v in item.get("modelVersions") or [] if v.get("supportsGeneration") is not False]
            entry = entry_from_version(versions[0], item, kind) if versions else None
            if entry:
                out.append(entry)
        return out

    def version(self, version_id: int, kind: str = "checkpoint") -> dict | None:
        body = self._get(f"/model-versions/{int(version_id)}", "find the model version")
        return entry_from_version(body, None, kind) if body else None

    def versions(self, model_id: int, kind: str = "checkpoint") -> list[dict]:
        """Every version of a model that Civitai can generate with, newest first (a model page can hold many)."""
        body = self._get(f"/models/{int(model_id)}", "find the model")
        if not body:
            return []
        if kind == "checkpoint" and str(body.get("type", "")).upper() == "LORA":
            kind = "lora"
        out = []
        for version in body.get("modelVersions") or []:
            if version.get("supportsGeneration") is False:
                continue
            entry = entry_from_version(version, body, kind)
            if entry:
                out.append(entry)
        return out

    def by_hash(self, sha256: str, kind: str = "checkpoint") -> dict | None:
        body = self._get(f"/model-versions/by-hash/{sha256}", "find the file by its hash")
        return entry_from_version(body, None, kind) if body else None

    def resolve(self, text: str, kind: str = "checkpoint") -> list[dict]:
        """What a search box holds -> matching entries (one for a link, AIR or id; a list for words)."""
        what, value = parse_ref(text)
        if what == "query":
            return self.search(value, kind)
        if what == "model":
            return self.versions(value, kind)
        if what == "air":
            ids = re.search(r":(\d+)@(\d+)", value)
            if not ids:
                return []
            what, value = "model_version", (int(ids.group(1)), int(ids.group(2)))
        if what == "version":
            found = self.version(value, kind)
            if not found:
                return []
            what, value = "model_version", (found["model_id"], found["version_id"])
        siblings = self.versions(value[0], kind)   # the version asked for first, then its siblings
        chosen = [e for e in siblings if e["version_id"] == value[1]]
        if not chosen:
            found = self.version(value[1], kind)
            chosen = [found] if found else []
        return chosen + [e for e in siblings if e["version_id"] != value[1]]


# ---- generation ----

def step_input(model: dict, args: dict) -> dict:
    """Normalized arguments -> one imageGen step's input."""
    family = FAMILIES[model["civitai"]["ecosystem"]]
    data = wire_args(model, args)
    data.update(engine="sdcpp", ecosystem=model["civitai"]["ecosystem"])
    data[model["civitai"]["model_field"]] = model["endpoint_id"]
    data["operation"] = "createVariant" if data.get("image") else "createImage"
    if data["operation"] == "createImage":
        data.pop("strength", None)
    step = family["multiple"]
    for side in ("width", "height"):
        if isinstance(data.get(side), (int, float)):
            data[side] = max(family["size"][0], int(round(data[side] / step) * step))
    if not family["clip_skip"]:
        data.pop("clipSkip", None)
    if not data.get("loras"):
        data.pop("loras", None)
    return data


def workflow(model: dict, args: dict, mature: bool) -> dict:
    body = {"steps": [{"$type": "imageGen", "name": "image", "input": step_input(model, args)}],
            "upgradeMode": "manual", "tags": [TAG]}
    if mature:
        body.update(currencies=["blue", "yellow"], allowMatureContent=True)
    else:
        body.update(currencies=["blue"], allowMatureContent=False)
    return body


def spent(body: dict) -> str:
    """'3 blue Buzz' from a workflow's transactions (or its cost)."""
    tx = (body.get("transactions") or {}).get("list") or []
    parts = [f"{t.get('amount')} {CURRENCY_LABELS.get(t.get('accountType'), t.get('accountType'))}" for t in tx
             if t.get("type") == "debit"]
    if parts:
        return " + ".join(parts) + " Buzz"
    total = (body.get("cost") or {}).get("total")
    return f"{total:g} Buzz" if isinstance(total, (int, float)) else ""


def _blocked(step: dict) -> list[str]:
    reasons = []
    for job in step.get("jobs") or []:
        if job.get("blockedReason") or job.get("reason") == "blocked":
            reasons.append(str(job.get("blockedReason") or "blocked"))
    return reasons


class Client:
    def __init__(self, key: str, timeout: float, session=None, *, sleep=time.sleep, clock=time.monotonic):
        self.session = session or http.session()
        self.key = key.strip()
        self.headers = {"Authorization": f"Bearer {self.key}", "User-Agent": http.USER_AGENT}
        self.root = http.base_url("civitai", API)
        self.timeout, self.sleep, self.clock = timeout, sleep, clock
        self.mature = False   # forge.run sets it from Settings → Cloud API

    def _post(self, path: str, body: dict, what: str) -> dict:
        r = self.session.post(f"{self.root}{path}", json=body, headers=self.headers, timeout=120)
        return http.check(r, LABEL, what, HINTS).json() or {}

    def estimate(self, model: dict, args: dict) -> dict:
        """{"buzz", "insufficient", "spent"} for one request, priced by Civitai without running it."""
        body = self._post("/v2/consumer/workflows?whatif=true", workflow(model, args, self.mature),
                          "price the request")
        tx = body.get("transactions")
        total = (body.get("cost") or {}).get("total")
        return {"buzz": float(total) if isinstance(total, (int, float)) else None,
                "insufficient": tx is None or bool((tx or {}).get("insufficientBuzz")), "spent": spent(body)}

    def balance(self) -> dict:
        r = self.session.get(http.base_url("civitai_buzz", BUZZ_URL), headers=self.headers, timeout=30)
        data = (((http.check(r, LABEL, "report the Buzz balance").json() or {}).get("result") or {}).get("data")
                or {}).get("json") or {}
        return {k: data.get(k) for k in ("blue", "green", "yellow") if isinstance(data.get(k), (int, float))}

    def cancel(self, workflow_id: str) -> None:
        try:
            self.session.request("DELETE", f"{self.root}/v2/consumer/workflows/{workflow_id}", headers=self.headers,
                                 timeout=30)
        except Exception:
            pass

    def run(self, model: dict, args: dict, *, on_status=None, should_stop=None) -> Result:
        title = model.get("title", model["endpoint_id"])
        body = self._post("/v2/consumer/workflows?wait=0", workflow(model, args, self.mature), "accept the request")
        if (body.get("transactions") or {}).get("insufficientBuzz"):
            raise CloudError(self._short(body))
        workflow_id = body.get("id")
        if not workflow_id:
            raise CloudError("Civitai accepted the request but sent no workflow id.")
        started, polls = self.clock(), 0
        while str(body.get("status", "")).lower() in RUNNING:
            if should_stop and should_stop():
                self.cancel(workflow_id)
                raise Interrupted("Interrupted: the request was cancelled at Civitai (refunded if it had not started).")
            if self.clock() - started > self.timeout:
                self.cancel(workflow_id)
                raise CloudError(f"No result after {int(self.timeout)} s; the request was cancelled at Civitai.")
            if on_status:
                on_status("queued" if body.get("status") in ("unassigned", "preparing", "scheduled") else "running",
                          None)
            self.sleep(POLL[min(polls, len(POLL) - 1)])
            polls += 1
            r = self.session.get(f"{self.root}/v2/consumer/workflows/{workflow_id}", headers=self.headers,
                                 timeout=60)
            body = http.check(r, LABEL, "report the status").json() or {}
        status = str(body.get("status", "")).lower()
        step = (body.get("steps") or [{}])[0]
        if status != "succeeded":
            errors = "; ".join((step.get("output") or {}).get("errors") or []) or ", ".join(_blocked(step))
            raise CloudError(f"Civitai could not run {title} ({status}){': ' + errors if errors else ''}.")
        if on_status:
            on_status("downloading", None)
        files, withheld = [], 0
        for image in (step.get("output") or {}).get("images") or []:
            link = image.get("url")
            if not link or image.get("available") is False:
                withheld += 1
                continue
            r = self.session.get(link, headers={"User-Agent": http.USER_AGENT}, timeout=600)
            files.append(http.check(r, LABEL, "send the picture").content)
        cost = spent(body)
        note = f"{cost} spent." if cost else ""
        if withheld:
            note += (f" {withheld} picture(s) withheld: Civitai found them mature, and blue Buzz pays for "
                     "safe-for-work pictures only." if not self.mature else f" {withheld} picture(s) withheld by Civitai.")
        if not files:
            reasons = ", ".join(_blocked(step))
            raise CloudError(f"Civitai made no picture this extension can show.{' ' + note.strip() if note else ''}"
                             f"{' (' + reasons + ')' if reasons else ''}")
        return Result(images=files, seed=(step.get("input") or {}).get("seed"), note=note.strip())

    @staticmethod
    def _short(body: dict) -> str:
        return ("Civitai: not enough Buzz for this request" + (f" ({spent(body)})" if spent(body) else "") +
                ". Blue Buzz pays for safe-for-work pictures; mature ones need yellow Buzz.")


PROVIDER = Provider(
    id="civitai", label=LABEL, key_setting="cloud_api_civitai_key", env=("CIVITAI_API_TOKEN", "CIVITAI_API_KEY"),
    catalog="remote", refresh=False, key_for_catalog=False, site="https://civitai.com/models",
    make_client=lambda key, timeout: Client(key, timeout),
    price_note="Civitai prices each request in Buzz.", fallback_options=("custom_api_key",), currency="buzz")


KEEP = 200   # models kept in the stored list besides favorites (the most recently found)


def remember(entries: list[dict], favorites=()):
    """Add found models to cache/civitai_catalog.json (so they can be picked, pasted back and run after a restart)
    and return the catalog. Favorites always stay; of the rest, the newest KEEP."""
    from ..catalog import load_catalog, save_downloaded

    favorites = set(favorites)
    current = [m for m in load_catalog("civitai").models if m["endpoint_id"] != LOCAL]
    new = {e["air"] for e in entries}
    kept = [m for m in current if m["endpoint_id"] not in new]
    favs = [m for m in kept if m["endpoint_id"] in favorites]
    rest = [m for m in kept if m["endpoint_id"] not in favorites][-KEEP:]
    return save_downloaded("civitai", catalog_doc(entries, favs + rest))
