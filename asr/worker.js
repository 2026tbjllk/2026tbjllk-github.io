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

  // hf-mirror 对小型 JSON 配置不返回 CORS 头，浏览器会拦截。
  // 把这些小配置文件放在站点同源 asr/model/ 下，由 env.fetch 重定向读取；
  // 41 MB 的 ONNX 权重仍从镜像下载（镜像对 .onnx 带 CORS）。
  var nativeFetch = self.fetch.bind(self);
  env.fetch = async function (input, init) {
    var url = typeof input === "string" ? input : (input && input.url) || String(input);
    var m = url.match(/^https:\/\/(?:hf-mirror\.com|huggingface\.co)\/onnx-community\/whisper-tiny\/resolve\/main\/([^/?#]+)$/);
    if (m && !m[1].endsWith(".onnx")) {
      var localUrl = new URL("model/" + m[1], self.location.href).href;
      try {
        var res = await nativeFetch(localUrl, init);
        if (res.ok) return res;
      } catch (_) {}
    }
    return nativeFetch(input, init);
  };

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
