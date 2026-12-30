/*
 * Whisper 语音识别 Web Worker
 * 在后台线程加载 Transformers.js 与 Whisper-tiny ONNX 模型，避免阻塞界面。
 * 模型源与 CDN 均带自动回退，优先国内可访问的镜像。
 */
const LIB_URLS = [
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2",
  "https://unpkg.com/@huggingface/transformers@4.3.2",
];
const MODEL_HOSTS = [
  "https://hf-mirror.com/",
  "https://huggingface.co/",
];
const MODEL_ID = "onnx-community/whisper-tiny";

let lib = null;
let transcriber = null;

async function loadLibrary() {
  if (lib) return lib;
  let lastErr;
  for (const url of LIB_URLS) {
    try {
      lib = await import(url);
      return lib;
    } catch (e) {
      lastErr = e;
    }
  }
  throw new Error("推理库加载失败：" + (lastErr && lastErr.message ? lastErr.message : "CDN 不可达"));
}

async function loadModel() {
  if (transcriber) return transcriber;
  const { pipeline, env } = await loadLibrary();
  env.allowLocalModels = false;
  env.useBrowserCache = true;
  env.allowRemoteModels = true;

  let lastErr;
  for (const host of MODEL_HOSTS) {
    env.remoteHost = host;
    try {
      transcriber = await pipeline("automatic-speech-recognition", MODEL_ID, {
        dtype: "q8",
        progress_callback: (p) => {
          self.postMessage({ type: "progress", payload: p });
        },
      });
      self.postMessage({ type: "source", payload: host });
      return transcriber;
    } catch (e) {
      lastErr = e;
      self.postMessage({ type: "host-failed", payload: { host, message: e && e.message ? e.message : String(e) } });
    }
  }
  throw new Error("模型下载失败：" + (lastErr && lastErr.message ? lastErr.message : "请检查网络或稍后重试"));
}

self.onmessage = async (event) => {
  const { type, id, audio, options } = event.data || {};
  try {
    if (type === "load") {
      await loadModel();
      self.postMessage({ type: "loaded", id });
    } else if (type === "transcribe") {
      const model = await loadModel();
      const opts = {
        task: "transcribe",
        return_timestamps: true,
        chunk_length_s: 30,
        stride_length_s: 5,
      };
      if (options && options.language) opts.language = options.language;
      const result = await model(audio, opts);
      self.postMessage({ type: "result", id, payload: result });
    }
  } catch (err) {
    self.postMessage({ type: "error", id, payload: err && err.message ? err.message : String(err) });
  }
};
