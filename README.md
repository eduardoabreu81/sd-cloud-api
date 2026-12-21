# ☁️ Cloud API for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![reForge](https://img.shields.io/badge/reForge-Gradio_6-blue)](https://github.com/Panchovix/stable-diffusion-webui-reForge)
[![Gradio](https://img.shields.io/badge/Gradio-4.40_%7C_6-orange)](https://gradio.app/)
[![Version](https://img.shields.io/badge/Version-0.1.0-brightgreen)](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Changelog)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](LICENSE)
[![Wiki](https://img.shields.io/badge/📖-Wiki-blueviolet)](https://github.com/eduardoabreu81/sd-cloud-api/wiki)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) and [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** · **[📖 Full documentation on the Wiki](https://github.com/eduardoabreu81/sd-cloud-api/wiki)**

</div>

Generate images and videos with hosted models - GPT Image, Nano Banana, FLUX, Seedream, Wan, Kling and well over a thousand more - right from the txt2img and img2img tabs. Your prompt, size, seed, batch, img2img picture, inpaint mask and ImageStitch pictures go to the model you pick, and the results come back to the gallery with their parameters, like any local generation. No new tab, no local model to load.

Eight providers: **fal**, **WaveSpeed**, **Replicate**, **OpenRouter**, **Google AI Studio**, **OpenAI**, **Civitai**, where the community's own checkpoints and LoRAs run, paid with Buzz, and **NovelAI**, with its anime and furry models.

<p align="center">
  <img src=".github/images/ui_accordion.png" width="760" alt="The Cloud API accordion in txt2img with GPT Image 2.6 Flare picked: provider, Image / Video switch, model, price, the Forge controls it uses and ignores, and its model options"/>
</p>

> [!Important]
> You need an API key, and credit, from the provider you want to use. Every generation is billed by that provider to your account. The extension shows an estimate and asks before a run above your limit, but the provider's own price page is what counts.

---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Features](#-features)
- [Examples](#%EF%B8%8F-examples)
- [Providers](#-providers)
- [Installation](#-installation)
- [How to Use](#%EF%B8%8F-how-to-use)
- [Settings](#%EF%B8%8F-settings)
- [Not Supported](#-not-supported)
- [Tips](#-tips)
- [Documentation](#-documentation)
- [Credits](#-credits)

---

## 🆕 What's New

### v0.1.0 - First Release

- **Hosted models in txt2img and img2img** - pick a provider and a model in the **Cloud API** accordion and press **Generate (API)**
- **Eight providers** - fal, WaveSpeed, Replicate, OpenRouter, Google AI Studio, OpenAI, Civitai and NovelAI
- **NovelAI V3 to V5** - with Forge's sampler and schedule, A1111 weights converted and character prompts. Needs an Opus subscription or Anlas
- **Civitai checkpoints and LoRAs in the cloud** - search them or paste a link, pick the version, and generate with Forge's own sampler, schedule and clip skip, paid with blue Buzz
- **Images and videos** - an **Image / Video** switch next to the provider, and the clip plays in the WebUI's own player
- **Cost check before you spend** - an estimate for the whole run, and a question when it goes above your limit
- **Keys kept in the system keychain** - not in `config.json`

📖 **[Full changelog](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Changelog)**

---

## 🎯 Features

### 🔀 One Switch
*[Full details on the Wiki →](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Getting-Started)*

- On Forge Neo, the **API** UI preset turns cloud generation on. The Generate button becomes **Generate (API)**, and Sampling method, Schedule type and Refiner step aside
- Any other UI preset generates locally, as usual. Nothing changes until you pick **API**
- On reForge, an **Enable cloud generation** box in the accordion does the same
- The accordion has a **Use the API preset** button, so you don't need to look for the preset

### 🎛️ Forge's Controls Do the Work
*[Full details on the Wiki →](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Model-Options)*

- Prompt, negative prompt, width and height, seed, batch size and count, steps, CFG and denoising strength go to the matching field of the model
- The size goes as the model takes it: exact width and height, the closest aspect ratio, or the smallest resolution that fits
- img2img: the picture, the inpaint mask and the **ImageStitch** pictures become the model's input and reference pictures
- Controls the model doesn't use are dimmed, and the accordion lists what it uses and what it ignores
- The seed is kept inside the range each model accepts

### 🧩 Model Options
*[Full details on the Wiki →](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Model-Options)*

- What Forge has no control for (quality, style, rendering speed, audio, duration...) shows as **Model options**, labelled and filled with the model's defaults
- Extra picture boxes for models that take a picture with its own role, like the garment in a try-on
- **Advanced JSON** for anything else: any key there is sent as is and overrides a field above

### 💲 Cost Check
*[Full details on the Wiki →](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Cost-Estimates)*

- Before a run, the page asks the extension for an estimate of the whole run (batch count × batch size, size, quality, duration)
- Above your limit (US$ 0.25 by default) it asks before sending anything. **Cancel** sends nothing
- When a model has no price the extension can read, it asks before any run of more than one picture, and before every video
- **Generate Forever** is off while the API preset is on, so a loop can't run up a bill

### 🎬 Videos
*[Full details on the Wiki →](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Videos)*

- Text-to-video in txt2img, image-to-video in img2img (the img2img picture is the first frame)
- The **Video** switch lists only the providers that have video models, and moves off one that has none
- Duration, audio and the other video settings show as model options
- The clip is saved to your videos folder with its parameters in the file, and plays in the WebUI's player. The first frame goes to the gallery, so PNG Info and "Send to" work with it
- On reForge, the Cloud API also shows in the **Video** tab, with video models only

<p align="center">
  <img src=".github/images/ui_video.png" width="640" alt="The accordion with Output set to Video: Wan 2.2 on WaveSpeed, priced per second, with Duration as a model option"/>
</p>

### 🧾 Results Like a Local Generation

- Pictures are saved where Forge saves yours, in your format, with the grid when you ask for one
- The parameters name the provider, the model and the options you set. **PNG Info** and **Send to txt2img** bring them all back, model included
- Scripts that prepare the prompt (Dynamic Prompts, Wildcards) still run first
- The WebUI's HTTP API generates in the cloud too, one call at a time ([HTTP API on the Wiki](https://github.com/eduardoabreu81/sd-cloud-api/wiki/HTTP-API))
- With [Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo), the boxes you draw reach FLUX 3, Krea Edit, MOSS-Image and Ideogram models in the layout each one reads

### 🟦 Civitai
*[Full details on the Wiki →](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Providers#civitai)*

- Run the community's checkpoints and LoRAs (SD 1.5, SDXL, Pony, Illustrious, NoobAI, Flux.1, Anima, Qwen) without downloading them
- **Checkpoint box** - search by name, or paste a model link, version link, AIR or id. A model with many versions lists them all in a **Version** dropdown
- **LoRA box** - search or paste the same way; each LoRA picked is added as a line, with its weight, in one field you can edit. `<lora:…>` tags in the prompt work too, for the LoRAs you have
- **Checkpoint selected in Forge** - runs the checkpoint in Forge's own dropdown, found on Civitai by its CivitAI Browser Neo info or its hash
- Forge's sampler, schedule, clip skip, steps and CFG are used as they are. Picking a model of another family sets steps and CFG to that family's usual values (CFG 7 for SDXL, 3.5 for Flux.1...); a version of the same model keeps what you set
- Paid with **blue Buzz** by default: safe-for-work pictures only, as on Civitai itself. Yellow Buzz, for mature pictures, is a setting
- The cost check asks Civitai for the exact price in Buzz before a run. 🔄 shows your Buzz balance

<p align="center">
  <img src=".github/images/ui_civitai.png" width="640" alt="The Cloud API accordion with Civitai: a pasted model link, its Version dropdown, a LoRA added from the LoRA search, and the blue Buzz note"/>
</p>

<p align="center">
  <img src=".github/images/civitai_results.jpg" width="760" alt="Two pictures made on Civitai with the checkpoint selected in Forge: Sakura Matou reading in a cafe (Sam ANIMA Realistic with the sakura-m-fsn LoRA) and a red-haired girl with a clear umbrella on a rainy neon street (Illustrij)"/><br/>
  <sub><i>Both with the checkpoint selected in Forge, paid with blue Buzz. Left: "1girl, sakura matou, reading a book in a cozy cafe, warm window light, &lt;lora:sakura-m-fsn_v1_epoch40:0.7&gt;", 8 steps, CFG 1. Right: "1girl, red hair, walking in a rainy city street at night, transparent umbrella, neon lights, reflections", 20 steps, CFG 6.</i></sub>
</p>

### 🟪 NovelAI
*[Full details on the Wiki →](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Providers#novelai)*

- NAI Diffusion V5 (Full, Curated, Medium), V4.5, V4 and V3 (Anime and Furry), in txt2img, img2img and inpaint
- Forge's sampler and schedule are used. `(tag:1.2)` weights become NovelAI's own: `1.2::tag::` on V4 and later, `{tag}` on V3
- **Character prompts** on V4 and later: a line `CHAR: black hair` per character, `CHAR:B3: black hair` to place one on a 5×5 grid
- Model options for NovelAI's quality tags, negative preset, CFG rescale, Variety Boost and img2img noise
- **Opus without Anlas**, by default: NovelAI's Opus subscription covers pictures up to a 1024×1024 area, 28 steps and one at a time without spending Anlas, so size, steps and pictures are kept within that, and a note under the picture says what changed. The cost check shows when a Generate would spend Anlas, and your balance. NovelAI needs an Opus subscription or Anlas through the API: the site's free trial does not work there
- NovelAI's terms ask for every generation to be started by a person, so Batch count stays at 1 (Batch size can be up to 4)
- Based on [sdwebui-nai-api](https://github.com/Metachs/sdwebui-nai-api) by Metachs, updated to NovelAI's current API
- Built on NovelAI's current API and tested against a local stand-in of it, not yet with a paid account. If something goes wrong with Opus or Anlas, please [open an issue](https://github.com/eduardoabreu81/sd-cloud-api/issues)

### 🔐 Keys

- Each provider has its own key box in **Settings → Cloud API**
- Keys are moved to the system keychain (Windows Credential Manager, macOS Keychain, Secret Service on Linux) and the box is emptied. They never stay in `config.json` where a keychain exists
- Environment variables work too (`FAL_KEY`, `OPENAI_API_KEY`, `CIVITAI_API_TOKEN`...)
- Civitai also uses the key you set in [CivitAI Browser Neo](https://github.com/eduardoabreu81/sd-civitai-browser-neo), if there is one

---

## 🖼️ Examples

Edits made in img2img, each with a different provider. The pictures on the left were made in txt2img with the extension too.

<p align="center">
  <img src=".github/images/edit_raincoat.jpg" width="820" alt="A woman at a rainy bus stop holding a cardboard sign, before and after her yellow raincoat is turned red"/><br/>
  <sub><i>"Change her yellow raincoat to a bright red raincoat. Keep everything else exactly the same."</i></sub>
</p>

<p align="center">
  <img src=".github/images/edit_party_hats.jpg" width="820" alt="Four friends playing a board game at a kitchen table, before and after striped party hats are added"/><br/>
  <sub><i>"Put colorful striped paper party hats on all four people. Keep everything else exactly the same."</i></sub>
</p>

<p align="center">
  <img src=".github/images/edit_balloon.jpg" width="820" alt="Two hikers on a ridge above a sea of clouds at sunrise, before and after a striped hot air balloon is added"/><br/>
  <sub><i>"Add a large hot air balloon with red and white stripes floating above the sea of clouds. Keep everything else exactly the same."</i></sub>
</p>

---

## 🌐 Providers

| Provider | Images | Videos | Model list | Key |
|---|:---:|:---:|---|---|
| **fal** | ✅ | ✅ | Comes with the extension | [fal.ai](https://fal.ai/dashboard/keys) |
| **WaveSpeed** | ✅ | ✅ | Downloaded with your key (🔄) | [wavespeed.ai](https://wavespeed.ai/accesskey) |
| **Replicate** | ✅ | ✅ | Downloaded with your key (🔄) | [replicate.com](https://replicate.com/account/api-tokens) |
| **OpenRouter** | ✅ | ✅ | Comes with the extension, 🔄 updates it | [openrouter.ai](https://openrouter.ai/settings/keys) |
| **Google AI Studio** | ✅ | ✅ | Comes with the extension | [aistudio.google.com](https://aistudio.google.com/apikey) |
| **OpenAI** | ✅ | - | Comes with the extension | [platform.openai.com](https://platform.openai.com/api-keys) |
| **Civitai** | ✅ | - | Search box (millions of models) | [civitai.com](https://civitai.com/user/account) |
| **NovelAI** | ✅ | - | Comes with the extension | [novelai.net](https://novelai.net/image) (account settings, persistent API token) |

Google's Nano Banana models need billing turned on in your Google project: on the free tier they answer with an error, and the extension tells you so.

fal and NovelAI were built on their current APIs and tested against a local stand-in of each, not yet with a real account. If something goes wrong with them, please [open an issue](https://github.com/eduardoabreu81/sd-cloud-api/issues) with the message the extension shows.

📖 **[Providers on the Wiki →](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Providers)** - keys, model lists and what each one bills

---

## 📦 Installation

1. Open Forge Neo or reForge
2. Go to **Extensions** → **Install from URL**
3. Paste: `https://github.com/eduardoabreu81/sd-cloud-api`
4. Click **Install** and reload the WebUI

Requires [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) (Gradio 4.40) or [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge) (Gradio 6). The `keyring` package, which keeps the keys in the system keychain, is installed on first start.

---

## 🖱️ How to Use

1. **Settings → Cloud API**: paste the key of your provider and apply
2. In txt2img or img2img, pick the **API** UI preset (on reForge, tick **Enable cloud generation** in the **Cloud API** accordion)
3. In the **Cloud API** accordion, pick the provider, **Image** or **Video**, and the model. For WaveSpeed and Replicate, press 🔄 once to download the model list
4. Write the prompt, set the size and batch, and fill in any model options
5. Press **Generate (API)**

To go back to local generation, pick your usual UI preset (or untick the box on reForge).

---

## ⚙️ Settings

**Settings → Cloud API**:

<p align="center">
  <img src=".github/images/ui_settings.png" width="640" alt="Settings → Cloud API: one key box per provider, marked stored when the key is in the system keychain, the cost limit, picture format, safety checker, timeout and prompt scripts"/>
</p>

| Setting | Default | What it does |
|---|---|---|
| API keys | - | One box per provider. Moved to the system keychain on apply; type `-` to forget a stored key |
| Ask before a Generate estimated above | US$ 0.25 | The cost limit for the question before a run |
| Picture format to ask for | png | png, jpeg, webp, or the model's default, for models that let you choose |
| Safety checker | model default | On or off, for models that let you turn it off |
| Give up on a request after | 900 s | How long to wait for one picture or video |
| Civitai: pay with | Blue Buzz | Blue Buzz (safe-for-work pictures only) or yellow Buzz (mature pictures allowed) |
| Civitai: ask before a Generate estimated above | 250 Buzz | The cost limit for Civitai, in Buzz |
| NovelAI: stay within what Opus covers without Anlas | On | Keeps size, steps and pictures within what an Opus subscription covers without Anlas |
| Scripts that still prepare the prompt | Dynamic Prompts, Wildcards | Words from the titles of the scripts that run before a cloud generation |

---

## 🚫 Not Supported

- **Hires. fix** does not run on cloud pictures. Send the picture to img2img or Extras to upscale it with a local model
- **Generate Forever** is off with the API preset. Use batch count for several runs
- **OpenAI** has no video models
- **Civitai**: pictures only (no video), no inpaint mask (img2img works), and Chroma, Flux.2 and other families its generator runs differently are not offered. Blue Buzz never pays for mature pictures
- **NovelAI**: Batch count above 1 (NovelAI's terms), Vibe Transfer, Director references and the image tools (upscale, background removal) are not offered
- **Estimates** are missing for models billed by tokens (OpenAI GPT Image, some OpenRouter models) and for every Replicate model, because Replicate publishes no prices through its API. For these, check the provider's page. The extension still asks before a run of more than one picture
- **More than three extra pictures**: the accordion has three extra picture boxes. A model that takes more gets the rest through Advanced JSON, as picture URLs
- The X/Y/Z plot has no axis for the cloud model

---

## 💡 Tips

- Start with one picture at a small size to see what a model does before a batch
- The accordion shows each model's price as the provider writes it, and which of Forge's controls it uses
- Press ★ next to a model to keep it at the top of the list
- Your choice of provider, model and output is remembered across restarts, per tab

---

## 📚 Documentation

Everything lives on the **[Wiki](https://github.com/eduardoabreu81/sd-cloud-api/wiki)**:

| | |
|---|---|
| **Getting started** | [Getting Started](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Getting-Started) · [Providers](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Providers) |
| **Features** | [Model Options](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Model-Options) · [Cost Estimates](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Cost-Estimates) · [Videos](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Videos) · [Regional Boxes Layouts](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Regional-Boxes-Layouts) |
| **Advanced** | [HTTP API](https://github.com/eduardoabreu81/sd-cloud-api/wiki/HTTP-API) |
| **Release** | [Changelog](https://github.com/eduardoabreu81/sd-cloud-api/wiki/Changelog) |

---

## 📄 Credits

- **[ComfyUI-fal-API](https://github.com/gokayfem/ComfyUI-fal-API)** by gokayfem (Apache-2.0) - the model registry format the fal catalog builder reads
- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** by Panchovix
- **[keyring](https://github.com/jaraco/keyring)** by Jason R. Coombs - access to the system keychain
- **[sdwebui-nai-api](https://github.com/Metachs/sdwebui-nai-api)** by Metachs (zlib) - the base of the NovelAI provider: its request layout, presets and weight conversion

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE)

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[📖 Wiki](https://github.com/eduardoabreu81/sd-cloud-api/wiki)** • **[Report Bug](https://github.com/eduardoabreu81/sd-cloud-api/issues)** • **[Request Feature](https://github.com/eduardoabreu81/sd-cloud-api/issues)** • **[Discussions](https://github.com/eduardoabreu81/sd-cloud-api/discussions)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
