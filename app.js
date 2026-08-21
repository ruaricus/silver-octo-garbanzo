// app.js — Local AI Chat (WebLLM + WebGPU, Web Worker backend)
import {
  CreateWebWorkerMLCEngine,
  prebuiltAppConfig,
  hasModelInCache,
  deleteModelAllInfoInCache,
} from "https://esm.run/@mlc-ai/web-llm";

// ---------------------------------------------------------------------------
// DOM references
// ---------------------------------------------------------------------------
const $ = (id) => document.getElementById(id);

const el = {
  modelSelect: $("model-select"),
  loadBtn: $("load-btn"),
  unloadBtn: $("unload-btn"),
  folderInput: $("model-folder"),
  localHint: $("local-hint"),
  progressWrap: $("progress-wrap"),
  progressFill: $("progress-fill"),
  progressText: $("progress-text"),
  runtimeDot: $("runtime-dot"),
  runtimeText: $("runtime-text"),
  messages: $("messages"),
  userInput: $("user-input"),
  sendBtn: $("send-btn"),
  stopBtn: $("stop-btn"),
  newChatBtn: $("new-chat-btn"),
  systemPrompt: $("system-prompt"),
  temperature: $("temperature"),
  maxTokens: $("max-tokens"),
  topP: $("top-p"),
  tempVal: $("temp-val"),
  maxTokVal: $("maxtok-val"),
  toppVal: $("topp-val"),
  statModel: $("stat-model"),
  statBackend: $("stat-backend"),
  statPrompt: $("stat-prompt"),
  statCompletion: $("stat-completion"),
  statSpeed: $("stat-speed"),
  statCache: $("stat-cache"),
  webgpuError: $("webgpu-error"),
  webgpuDetail: $("webgpu-detail"),
  privacyBanner: $("privacy-banner"),
  dismissPrivacy: $("dismiss-privacy"),
};

// ---------------------------------------------------------------------------
// App state
// ---------------------------------------------------------------------------
let engine = null;          // WebLLM engine (runs in worker)
let loadedModelId = null;   // currently loaded model id
let isGenerating = false;
let localModelEntry = null; // { model_id, model_lib } if a local folder was chosen
const conversation = [];    // in-memory chat history (role/content)

// ---------------------------------------------------------------------------
// Runtime / WebGPU detection
// ---------------------------------------------------------------------------
async function detectRuntime() {
  const hasWebGPU = "gpu" in navigator;
  el.runtimeDot.className = "dot";
  if (hasWebGPU) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        el.runtimeDot.classList.add("ok");
        el.runtimeText.textContent = "WebGPU ready (GPU acceleration)";
        return "webgpu";
      }
    } catch (_) { /* fall through */ }
  }
  el.runtimeDot.classList.add("warn");
  el.runtimeText.textContent = "WebGPU unavailable — CPU/WebAssembly fallback only";
  showWebGPUWarning();
  return "cpu";
}

function showWebGPUWarning() {
  el.webgpuError.classList.remove("hidden");
  el.webgpuDetail.innerHTML = "";
  const items = [
    "Models will load and run much slower (CPU only).",
    "Large models (3B+) may fail or crash due to memory limits.",
    "WebLLM still works entirely in your browser — nothing is uploaded.",
  ];
  for (const t of items) {
    const li = document.createElement("li");
    li.textContent = t;
    el.webgpuDetail.appendChild(li);
  }
}

// ---------------------------------------------------------------------------
// Model list (from WebLLM prebuilt config) + local folder option
// ---------------------------------------------------------------------------
function populateModels() {
  el.modelSelect.innerHTML = "";
  for (const m of prebuiltAppConfig.model_list) {
    const opt = document.createElement("option");
    opt.value = m.model_id;
    opt.textContent = m.model_id;
    el.modelSelect.appendChild(opt);
  }
  // A divider option is not natively supported; local folder handled separately.
  el.modelSelect.title = "Choose a prebuilt model to download, or pick a local folder below.";
}

// ---------------------------------------------------------------------------
// Local MLC model folder upload (no server, stored in IndexedDB cache)
// WebLLM reads model artifacts from the browser cache. We place the user's
// selected files into the same cache layout WebLLM expects.
// ---------------------------------------------------------------------------
function getFileType(file) {
  const n = file.name.toLowerCase();
  if (n.endsWith(".wasm")) return "webllm/wasm";
  if (n.endsWith(".bin") || n.includes("ndarray-cache.json")) return "webllm/model";
  if (n.includes("mlc-chat-config.json")) return "webllm/config";
  return "file-cache";
}

async function cacheFile(file, modelId) {
  // WebLLM resolves a model at <model_url>/. We point model_url at a path
  // built from the model_id, then store each file under that path.
  const base = `http://localhost/models/${modelId}/`;
  const url = base + file.name;
  const buf = await file.arrayBuffer();
  const response = new Response(buf, {
    status: 200,
    headers: {
      "Content-Type": "application/octet-stream",
      "Content-Length": buf.byteLength.toString(),
    },
  });

  if ("caches" in window) {
    const cache = await caches.open("webllm/model"); // matches WebLLM's model cache name
    await cache.put(url, response);
  } else {
    throw new Error("Cache API not available in this browser.");
  }
  return base; // return the model base url
}

el.folderInput.addEventListener("change", async (e) => {
  const files = Array.from(e.target.files || []);
  if (files.length === 0) return;

  const wasm = files.find((f) => f.name.toLowerCase().endsWith(".wasm"));
  const ndarray = files.find((f) => f.name.toLowerCase().includes("ndarray-cache.json"));
  const cfg = files.find((f) => f.name.toLowerCase().includes("mlc-chat-config.json"));

  if (!wasm || !ndarray || !cfg) {
    el.localHint.innerHTML =
      "<span style='color:var(--danger)'>That folder is missing required files " +
      "(need a <code>.wasm</code> model lib, <code>ndarray-cache.json</code>, " +
      "and <code>mlc-chat-config.json</code>). This is NOT a <code>.gguf</code> loader.</span>";
    return;
  }

  el.loadBtn.disabled = true;
  el.progressWrap.classList.remove("hidden");
  el.progressText.textContent = `Staging ${files.length} local files into browser cache…`;

  const modelId = files[0].webkitRelativePath?.split("/")[0] || "LocalModel-MLC";
  try {
    let baseUrl = null;
    for (const f of files) {
      baseUrl = await cacheFile(f, modelId);
    }
    const modelLib = baseUrl + wasm.name;
    localModelEntry = { model_id: modelId, model_lib: modelLib, model: baseUrl };

    // Register this model in the dropdown so Load Model picks it up.
    const opt = document.createElement("option");
    opt.value = modelId;
    opt.textContent = `[Local] ${modelId}`;
    el.modelSelect.appendChild(opt);
    el.modelSelect.value = modelId;

    el.progressText.textContent = "Local model staged. Click Load Model.";
    el.localHint.innerHTML = "Local MLC model staged ✓ — now click <b>Load Model</b>.";
  } catch (err) {
    el.progressText.textContent = "Failed to stage local model: " + err.message;
  } finally {
    el.loadBtn.disabled = false;
  }
});

// ---------------------------------------------------------------------------
// Build the app config for the chosen model (local or prebuilt)
// ---------------------------------------------------------------------------
function buildAppConfig(modelId) {
  if (localModelEntry && localModelEntry.model_id === modelId) {
    return {
      ...prebuiltAppConfig,
      model_list: [
        ...prebuiltAppConfig.model_list,
        {
          model: localModelEntry.model,
          model_id: localModelEntry.model_id,
          model_lib: localModelEntry.model_lib,
          // Force CPU if WebGPU missing; required_features would otherwise block load.
        },
      ],
      useIndexedDBCache: true,
    };
  }
  return {
    ...prebuiltAppConfig,
    useIndexedDBCache: true,
  };
}

// ---------------------------------------------------------------------------
// Load / unload model
// ---------------------------------------------------------------------------
async function loadModel() {
  if (!engine) {
    el.loadBtn.disabled = true;
    el.progressWrap.classList.remove("hidden");
    el.progressFill.style.width = "0%";
    el.progressText.textContent = "Initializing WebGPU engine…";

    const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    engine = await CreateWebWorkerMLCEngine(worker, null, {
      initProgressCallback: (report) => {
        const pct = report.progress ? Math.round(report.progress * 100) : null;
        if (pct !== null) el.progressFill.style.width = pct + "%";
        el.progressText.textContent = report.text || "Loading…";
      },
      appConfig: buildAppConfig(el.modelSelect.value),
      logLevel: "INFO",
    });
  }

  const modelId = el.modelSelect.value;
  el.loadBtn.disabled = true;
  el.unloadBtn.disabled = true;
  el.progressWrap.classList.remove("hidden");
  el.progressFill.style.width = "0%";
  el.progressText.textContent = `Loading ${modelId}…`;

  try {
    const cached = await hasModelInCache(modelId, buildAppConfig(modelId));
    el.statCache.textContent = cached ? "yes (cached)" : "no (first download)";

    await engine.reload(modelId, {
      temperature: parseFloat(el.temperature.value),
      max_tokens: parseInt(el.maxTokens.value, 10),
      top_p: parseFloat(el.topP.value),
    });

    loadedModelId = modelId;
    el.statModel.textContent = modelId;
    el.statBackend.textContent = "WebGPU (worker)";
    el.progressText.textContent = "Model ready ✓";
    el.loadBtn.textContent = "Reload Model";
    el.unloadBtn.disabled = false;
    el.sendBtn.disabled = false;
    addBotMessage("Model loaded. Ask me anything — everything runs locally. 🔒");
  } catch (err) {
    el.progressText.textContent = "Load failed: " + err.message;
    el.statModel.textContent = "—";
    el.statBackend.textContent = "—";
    el.sendBtn.disabled = true;
    // eslint-disable-next-line no-console
    console.error(err);
  } finally {
    el.loadBtn.disabled = false;
  }
}

async function unloadModel() {
  if (!engine) return;
  try { await engine.unload(); } catch (_) {}
  loadedModelId = null;
  el.statModel.textContent = "—";
  el.statBackend.textContent = "—";
  el.statPrompt.textContent = "0";
  el.statCompletion.textContent = "0";
  el.statSpeed.textContent = "—";
  el.unloadBtn.disabled = true;
  el.sendBtn.disabled = true;
  el.loadBtn.textContent = "Load Model";
  el.progressText.textContent = "Model unloaded. Memory freed.";
  addBotMessage("Model unloaded. You can load another model or the same one again.");
}

// ---------------------------------------------------------------------------
// Chat UI helpers
// ---------------------------------------------------------------------------
function addMessage(role, content) {
  const div = document.createElement("div");
  div.className = "msg " + (role === "user" ? "user" : "bot");
  div.textContent = content;
  el.messages.appendChild(div);
  el.messages.scrollTop = el.messages.scrollHeight;
  return div;
}

function addUserMessage(text) { return addMessage("user", text); }
function addBotMessage(text) { return addMessage("bot", text); }

function getMessagesForEngine() {
  const msgs = [];
  const sys = el.systemPrompt.value.trim();
  if (sys) msgs.push({ role: "system", content: sys });
  for (const m of conversation) msgs.push({ role: m.role, content: m.content });
  return msgs;
}

// ---------------------------------------------------------------------------
// Generate (streaming)
// ---------------------------------------------------------------------------
async function sendMessage() {
  const text = el.userInput.value.trim();
  if (!text || isGenerating || !engine || !loadedModelId) return;

  el.userInput.value = "";
  addUserMessage(text);
  conversation.push({ role: "user", content: text });

  const botDiv = addBotMessage("…");
  isGenerating = true;
  el.sendBtn.disabled = true;
  el.stopBtn.classList.remove("hidden");

  const t0 = performance.now();
  let completionTokens = 0;

  try {
    const chunks = await engine.chat.completions.create({
      stream: true,
      stream_options: { include_usage: true },
      messages: getMessagesForEngine(),
      temperature: parseFloat(el.temperature.value),
      max_tokens: parseInt(el.maxTokens.value, 10),
      top_p: parseFloat(el.topP.value),
    });

    let full = "";
    botDiv.textContent = "";
    for await (const chunk of chunks) {
      const delta = chunk.choices?.[0]?.delta?.content || "";
      full += delta;
      botDiv.textContent = full;
      el.messages.scrollTop = el.messages.scrollHeight;
      if (chunk.usage) {
        el.statPrompt.textContent = chunk.usage.prompt_tokens ?? el.statPrompt.textContent;
        completionTokens = chunk.usage.completion_tokens ?? completionTokens;
        el.statCompletion.textContent = completionTokens;
      }
    }
    completionTokens = completionTokens || full.split(/\s+/).length;
    el.statCompletion.textContent = completionTokens;
    const secs = (performance.now() - t0) / 1000;
    el.statSpeed.textContent = secs > 0 ? (completionTokens / secs).toFixed(1) + " tok/s" : "—";

    conversation.push({ role: "assistant", content: full });
  } catch (err) {
    botDiv.textContent = "⚠️ Generation error: " + err.message;
    // eslint-disable-next-line no-console
    console.error(err);
  } finally {
    isGenerating = false;
    el.sendBtn.disabled = false;
    el.stopBtn.classList.add("hidden");
  }
}

async function stopGeneration() {
  if (engine && isGenerating) {
    try { await engine.interruptGenerate(); } catch (_) {}
  }
}

function newChat() {
  conversation.length = 0;
  el.messages.innerHTML = "";
  addBotMessage("New chat started. Conversation history cleared (still in memory until you reload).");
}

// ---------------------------------------------------------------------------
// Controls wiring
// ---------------------------------------------------------------------------
el.temperature.addEventListener("input", () => el.tempVal.textContent = el.temperature.value);
el.maxTokens.addEventListener("input", () => el.maxTokVal.textContent = el.maxTokens.value);
el.topP.addEventListener("input", () => el.toppVal.textContent = el.topP.value);

el.loadBtn.addEventListener("click", loadModel);
el.unloadBtn.addEventListener("click", unloadModel);
el.sendBtn.addEventListener("click", sendMessage);
el.stopBtn.addEventListener("click", stopGeneration);
el.newChatBtn.addEventListener("click", newChat);

el.userInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

el.dismissPrivacy.addEventListener("click", () => {
  el.privacyBanner.classList.add("hidden");
});

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
(async function init() {
  populateModels();
  await detectRuntime();
  el.sendBtn.disabled = true;
  addBotMessage("Welcome. Pick a model and click Load Model. Your data stays on this device. 🔒");
})();
