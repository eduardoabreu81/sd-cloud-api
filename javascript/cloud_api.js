// Cloud API for Forge Neo: the page side.
//
// The Python side writes a small JSON state per tab into a hidden textbox (#script_<tab>_cloud_api_state):
// {tab, active, provider, model, endpoint, layout, ignored}. From it this script:
//   - marks <body> (cxa-active-<tab>, cxa-ignore-<control>-<tab>) so style.css hides the controls a hosted model
//     never uses (sampler, schedule, refiner) and dims those the chosen model ignores;
//   - asks before a Generate that the server estimates above the limit in Settings → Cloud API;
//   - blocks Generate forever while the API preset is on: its menu entry is disabled, and a loop already running
//     is stopped, so no paid request repeats by itself;
//   - publishes window.sdCloudApi = {txt2img: {active, provider, endpoint, layout}, img2img: {...}} and fires
//     "sd-cloud-api-change", for other extensions (Regional Boxes picks its layout format from `layout`: "coords",
//     "moss", "ideogram" or "" when the model takes no layout).

(function () {
    "use strict";

    const TABS = ["txt2img", "img2img", "video"];   // video: reForge's Video tab
    const IGNORABLE = ["steps", "cfg", "neg", "denoise"];
    const SAMPLER_PROVIDERS = ["civitai", "novelai"];
    const EMPTY = {active: false, provider: "", model: "", endpoint: "", layout: "", ignored: []};
    let published = "";

    function app() {
        return typeof gradioApp === "function" ? gradioApp() : document;
    }

    function stateOf(tab) {
        const box = app().querySelector(`#script_${tab}_cloud_api_state textarea, #script_${tab}_cloud_api_state input`);
        if (!box || !box.value) return EMPTY;
        try {
            const s = JSON.parse(box.value);
            return {
                active: !!s.active, provider: s.provider || "", model: s.model || s.endpoint || "",
                endpoint: s.endpoint || "", layout: s.layout || "", ignored: Array.isArray(s.ignored) ? s.ignored : [],
            };
        } catch (e) {
            return EMPTY;
        }
    }

    function apply() {
        const body = document.body;
        const snapshot = {};
        for (const tab of TABS) {
            const s = stateOf(tab);
            snapshot[tab] = {active: s.active, provider: s.provider, endpoint: s.endpoint, layout: s.layout};
            body.classList.toggle(`cxa-active-${tab}`, s.active);
            // Civitai and NovelAI use Forge's own sampler and schedule
            body.classList.toggle(`cxa-sampler-${tab}`, s.active && SAMPLER_PROVIDERS.includes(s.provider));
            for (const key of IGNORABLE) body.classList.toggle(`cxa-ignore-${key}-${tab}`, s.active && s.ignored.includes(key));
        }
        const text = JSON.stringify(snapshot);
        if (text !== published) {
            published = text;
            window.sdCloudApi = snapshot;
            window.dispatchEvent(new CustomEvent("sd-cloud-api-change", {detail: snapshot}));
        }
    }

    // ---- ask before an expensive Generate ----

    function numberIn(id) {
        const el = app().querySelector(`#${id} input[type=number], #${id} input`);
        const v = el ? parseFloat(el.value) : NaN;
        return Number.isFinite(v) ? v : null;
    }

    function dropdownValues(tab) {
        const out = [];
        for (let i = 0; i < 6; i++) {
            const el = app().querySelector(`#script_${tab}_cloud_api_dropdown_${i} input`);
            out.push(el && el.offsetParent !== null ? el.value : null);
        }
        return out;
    }

    function toggleValues(tab) {
        const out = [];
        for (let i = 0; i < 6; i++) {
            const el = app().querySelector(`#script_${tab}_cloud_api_toggle_${i} input[type=checkbox]`);
            out.push(el && el.offsetParent !== null ? el.checked : null);
        }
        return out;
    }

    async function estimate(tab, model) {
        const payload = {
            tab, model,
            width: numberIn(`${tab}_width`), height: numberIn(`${tab}_height`),
            batch_size: numberIn(`${tab}_batch_size`), batch_count: numberIn(`${tab}_batch_count`),
            steps: numberIn(`${tab}_steps`),
            dropdowns: dropdownValues(tab), toggles: toggleValues(tab),
        };
        const r = await fetch("/sd-cloud-api/v1/estimate", {
            method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload),
        });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
    }

    const pending = new Set();

    async function onGenerateClick(e) {
        const button = e.target && e.target.closest ? e.target.closest("#txt2img_generate, #img2img_generate, #video_generate") : null;
        if (!button) return;
        const tab = button.id.split("_")[0];
        const s = stateOf(tab);
        if (!s.active) return;
        if (button.dataset.cxaGo === "1") {
            delete button.dataset.cxaGo;
            return;
        }
        e.preventDefault();
        e.stopImmediatePropagation();
        if (pending.has(tab)) return;
        pending.add(tab);
        try {
            let go = true;
            try {
                const r = await estimate(tab, s.model);
                if (r.confirm) go = window.confirm(`${r.message}\n\nGenerate (API)?`);
            } catch (err) {
                go = window.confirm("Cloud API could not estimate the price of this Generate.\n\nGenerate (API) anyway?");
            }
            if (go) {
                button.dataset.cxaGo = "1";
                button.click();
            }
        } finally {
            pending.delete(tab);
        }
    }

    // ---- Generate forever stays off with the API preset ----

    function tabOfTarget(target) {
        const id = target && target.id ? target.id : "";
        const m = /^(txt2img|img2img|video)_(generate|interrupt)$/.exec(id);
        return m ? m[1] : null;
    }

    function onContextMenu(e) {
        const tab = tabOfTarget(e.composedPath ? e.composedPath()[0] : e.target);
        if (!tab || !stateOf(tab).active) return;
        const menu = app().querySelector("#context-menu");
        if (!menu) return;
        for (const entry of menu.querySelectorAll("a")) {
            if (entry.textContent.trim() !== "Generate forever") continue;
            const off = document.createElement("span");
            off.className = "cxa-menu-off";
            off.textContent = "Generate forever (off with the API preset)";
            off.setAttribute("aria-disabled", "true");
            entry.replaceWith(off);
        }
    }

    function toast(text) {
        const el = document.createElement("div");
        el.className = "cxa-toast";
        el.setAttribute("role", "status");
        el.textContent = text;
        document.body.appendChild(el);
        setTimeout(() => el.remove(), 6000);
    }

    function stopForeverLoops() {
        // regen_txt2img / regen_img2img are the intervals Forge's contextMenus.js keeps for Generate forever
        /* global regen_txt2img, regen_img2img */
        try {
            if (stateOf("txt2img").active && typeof regen_txt2img !== "undefined" && regen_txt2img) {
                clearInterval(regen_txt2img);
                regen_txt2img = null; // eslint-disable-line no-global-assign
                toast("Generate forever stopped: the API preset generates one paid run at a time.");
            }
            if (stateOf("img2img").active && typeof regen_img2img !== "undefined" && regen_img2img) {
                clearInterval(regen_img2img);
                regen_img2img = null; // eslint-disable-line no-global-assign
                toast("Generate forever stopped: the API preset generates one paid run at a time.");
            }
        } catch (e) {
            // an older Forge without these globals: nothing to stop
        }
    }

    // ---- wiring ----

    let wired = false;

    function wire() {
        apply();
        if (wired) return;
        wired = true;
        document.addEventListener("click", onGenerateClick, true);
        document.addEventListener("contextmenu", onContextMenu);
        // Gradio writes the state boxes without touching the DOM tree, so onAfterUiUpdate can miss a change:
        // read them again twice a second (two lookups and a JSON parse)
        setInterval(() => {
            apply();
            stopForeverLoops();
        }, 500);
    }

    if (typeof onUiLoaded === "function") onUiLoaded(wire);
    if (typeof onAfterUiUpdate === "function") onAfterUiUpdate(apply);
})();
