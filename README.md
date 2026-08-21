# Local AI Chat (WebGPU)

A 100% browser-based, private ChatGPT-like app for Chrome / ChromeOS.
No backend, no API keys, no cloud, no installs. Everything runs locally with
**WebLLM** (`@mlc-ai/web-llm`) accelerated by **WebGPU**, executed inside a
**Web Worker** so the UI never blocks.

---

## Folder structure

```
local-ai-chat/
├── index.html      # UI markup
├── style.css       # styling
├── app.js          # main logic: WebLLM engine, chat, controls
├── worker.js       # Web Worker that hosts the WebLLM engine
└── README.md       # this file
```

That's the entire app. No build step, no `npm install`, no Node.

---

## How to run it (static site)

You need to serve the folder over `http://` (not `file://`) because WebGPU,
Web Workers with ES modules, and the Cache API are blocked on `file://` URLs
in Chrome. You do **not** need Linux, Python, or any server software installed
— you can use a free static host, or one of the no-install options below.

### Option A — Host it (easiest, zero install)
Upload the folder to any static host and open it in Chrome:
- GitHub Pages (drag the folder into a repo, enable Pages)
- Netlify Drop (https://app.netlify.com/drop) — just drop the folder
- Cloudflare Pages / Vercel / Firebase Hosting

Then open the published URL in Chrome on your Chromebook.

### Option B — Serve from your Chromebook without installing anything
Chrome can't easily start a local web server by itself, but you can use a
**browser-based static server** (no software install):
1. Open https://thomasxii.com/p/ (or any "serve files from this device"
   PWA / web tool) — or install the **"Web Server for Chrome"** extension
   from the Chrome Web Store (it's a Chrome extension, not Linux/Python).
2. Point it at the `local-ai-chat` folder.
3. Visit the shown `http://localhost:…` URL in Chrome.

> Why not `file://`? Opening `index.html` directly fails because Chrome blocks
> ES-module Workers, WebGPU, and the model Cache API on `file://` origins.
> A local `http://localhost` origin (via an extension or static host) satisfies
> the security requirements with no OS-level install. This is the **minimum
> workaround** and does not require Linux.

### Option C — If you later have access to a terminal (not required here)
```bash
npx serve local-ai-chat
# then open the printed http://localhost:3000 in Chrome
```
`npx serve` is optional convenience only; the app itself needs no Node.

---

## Using the app

1. Open the page in **Chrome 113+** (ChromeOS latest channel recommended).
2. The top bar shows runtime detection: `WebGPU ready` (green) or a warning.
3. Pick a model from the dropdown (e.g. `Llama-3.2-1B-Instruct-q4f16_1-MLC`).
4. Click **Load Model**. First load downloads + caches the model (progress bar).
   Later loads come from the browser cache — no re-download.
5. Type a message, press Enter. Tokens stream in. Use **Stop** to abort.
6. **New Chat** clears the in-memory history. **Unload** frees GPU/model memory.
7. Adjust temperature / max tokens / top-p and the system prompt any time
   (applied on next generation / reload).

### Loading a model from a local folder
Use **"Load local MLC model folder"** to pick an unzipped model directory from
your Chromebook (e.g. from a USB drive or downloaded zip). The files are copied
into the browser's own cache — **nothing is uploaded anywhere**. See the
compatibility section for the exact file layout required.

---

## What this can and cannot load

### CAN load
- **WebLLM prebuilt models** (downloaded automatically) — small quantized
  chat models such as Llama-3.2-1B/3B, Qwen2 0.5B/1.5B/7B, Phi-3, Gemma-2B,
  Mistral-7B, etc. These are **MLC-format** weights: `params_shard_*.bin` +
  a compiled `*.wasm` model library + tokenizer + `mlc-chat-config.json`.
- **A local MLC-format model folder** you provide (see above). The folder must
  contain: `ndarray-cache.json`, one or more `params_shard_*.bin`,
  `tokenizer.json` (and/or `tokenizer_config.json`), `mlc-chat-config.json`,
  and the matching `*-webgpu.wasm` model library.
- **Quantisation:** WebLLM models are pre-quantised (q4f16_1, q4f32_1, q0f16,
  q0f32, etc.). You choose the quant by choosing the model entry.

### CANNOT load
- ❌ **Raw `.gguf` files.** WebLLM does **not** read GGUF. (See the GGUF note
  below — this is intentional and not faked.)
- ❌ Safetensors / PyTorch / ONNX / GGUF directly.
- ❌ Models that need a custom architecture WebLLM hasn't compiled a library
  for. If a model isn't in the dropdown it generally can't run unless you
  supply a matching MLC `*.wasm` library via a custom `appConfig`.

### Why no GGUF?
A browser **can** open a `.gguf` file locally (the File API gives you the bytes
with no upload). But the *inference runtime* must understand the format. Among
browser runtimes:
- **WebLLM** (this app) uses MLC-compiled weights, **not** GGUF.
- **wllama** loads GGUF but its WebGPU path is **disabled/experimental** — it
  runs on WebAssembly/CPU only, with the whole GGUF duplicated into WASM memory
  (problematic on Chromebooks). It also is not as mature for chat UIs.
- **Sipp / llama.cpp-in-browser** loads GGUF with WebGPU, but requires
  `SharedArrayBuffer` + cross-origin isolation (`COOP`/`COEP` headers), which
  **cannot** be set on a plain static file/extension-served page without a
  server — violating the "no server" constraint.

So the closest practical, server-free, WebGPU-friendly choice is WebLLM with
MLC-format models. The code is modular: `buildAppConfig()` and the model list
are the only places that define what's loadable, so GGUF (via wllama/Sipp) could
be added later behind the same UI without rewriting the chat logic.

---

## Chromebook limitations (realistic)

Chromebooks are RAM- and VRAM-constrained (the GPU memory is usually shared
with system RAM). Be realistic:

- **Stick to ≤ 3B models.** On most Chromebooks, `Llama-3.2-1B` or `Qwen2-0.5B/1.5B`
  are the safe, usable choices. 7B models often crash with "device lost" / OOM.
- **Shared GPU memory:** Chrome's WebGPU heap is typically limited (often ~1–2 GB
  usable even if the device reports more). A 4-bit 3B model needs roughly
  1.5–2 GB resident; leave headroom for the browser and tabs.
- **Context window:** keep `max_tokens` modest (512–1024). Long histories grow
  the KV cache and can OOM. Use **New Chat** to reset.
- **Download size / storage:** model weights are cached in the browser. A 1B
  q4 model is ~0.7–1 GB; ensure enough free disk for the browser profile.
- **No swap:** if you hit OOM, the tab or GPU process dies. **Unload** when done.
- **CPU fallback:** without WebGPU the app still runs but slowly and may fail on
  larger models — prefer enabling WebGPU (see below).

### Enable WebGPU on ChromeOS
1. Open `chrome://flags`.
2. Enable **#enable-unsafe-webgpu** and **#enable-webgpu-developer-features**.
3. Restart Chrome. The top bar should show "WebGPU ready".

---

## Privacy
- Model weights and your prompts/conversations never leave the device.
- No analytics, no tracking, no network calls except fetching the chosen model
  weights (and the WebLLM library from the CDN on first load).
- The privacy banner states this in the UI.

## Notes on the architecture
- Inference runs in `worker.js` (a Web Worker) → UI stays responsive while
  generating.
- The WebLLM library + model weights are cached by the browser (Cache API /
  IndexedDB) so you don't re-download.
- The model is loaded as a GPU-resident WebGPU pipeline; we call `unload()` to
  release it. We do not keep duplicate JS copies of the weights.
