// worker.js — runs in a separate Web Worker thread so heavy inference
// never blocks the chat UI. It just forwards messages to WebLLM's engine handler.
import { WebWorkerMLCEngineHandler } from "https://esm.run/@mlc-ai/web-llm";

const handler = new WebWorkerMLCEngineHandler();
self.onmessage = (msg) => {
  handler.onmessage(msg);
};
