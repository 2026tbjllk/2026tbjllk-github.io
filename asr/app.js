/*
 * 中文语音识别页 —— 主线程
 * 负责音频解码/重采样、录音、与 Worker 通信、结果渲染与导出。
 */
(function () {
  "use strict";

  var TARGET_SR = 16000;
  var MAX_SECONDS = 300;
  var MAX_RECORD_SECONDS = 60;

  var el = {};
  var worker = null;
  var audioCtx = null;
  var recorder = null;
  var recStream = null;
  var recTimer = null;
  var recSeconds = 0;
  var modelReady = false;
  var currentAudio = null;      // Float32Array @16kHz
  var currentBlob = null;
  var currentDuration = 0;
  var audioUrl = null;
  var pendingJob = null;        // { id, start }
  var lastTranscribeStart = 0;
  var jobSeq = 0;

  function bind() {
    el.dropzone = document.getElementById("dropzone");
    el.fileInput = document.getElementById("file-input");
    el.btnRecord = document.getElementById("btn-record");
    el.btnPreload = document.getElementById("btn-preload");
    el.langSelect = document.getElementById("lang-select");
    el.status = document.getElementById("status");
    el.modelPill = document.getElementById("model-pill");
    el.progressWrap = document.getElementById("progress-wrap");
    el.progressLabel = document.getElementById("progress-label");
    el.progressPct = document.getElementById("progress-pct");
    el.progressFill = document.getElementById("progress-fill");
    el.progressFile = document.getElementById("progress-file");
    el.audioPreview = document.getElementById("audio-preview");
    el.waveCanvas = document.getElementById("wave-canvas");
    el.inputAudio = document.getElementById("input-audio");
    el.audioMeta = document.getElementById("audio-meta");
    el.resultEmpty = document.getElementById("result-empty");
    el.resultBody = document.getElementById("result-body");
    el.transcript = document.getElementById("transcript");
    el.resultStats = document.getElementById("result-stats");
    el.chunks = document.getElementById("chunks");
    el.btnCopy = document.getElementById("btn-copy");
    el.btnTxt = document.getElementById("btn-txt");
    el.btnSrt = document.getElementById("btn-srt");
  }

  function setStatus(text, cls) {
    el.status.textContent = text;
    el.status.className = "status" + (cls ? " " + cls : "");
  }

  function setPill(text, cls) {
    el.modelPill.textContent = text;
    el.modelPill.className = "pill" + (cls ? " " + cls : "");
  }

  function getCtx() {
    if (!audioCtx) {
      var AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
    }
    if (audioCtx.state === "suspended") audioCtx.resume();
    return audioCtx;
  }

  function initWorker() {
    worker = new Worker("worker.js", { type: "module" });
    worker.onmessage = function (e) {
      var m = e.data || {};
      if (m.type === "progress") {
        var p = m.payload || {};
        if (typeof p.progress === "number") {
          el.progressWrap.hidden = false;
          el.progressPct.textContent = Math.round(p.progress) + "%";
          el.progressFill.style.width = Math.min(100, Math.max(0, p.progress)) + "%";
          el.progressLabel.textContent = p.status === "download" ? "正在下载模型权重…" :
            (p.status === "initiate" ? "正在连接模型源…" : "正在准备模型…");
          el.progressFile.textContent = p.file ? String(p.file).split("/").pop() : "";
        }
      } else if (m.type === "host-failed") {
        setStatus("模型源 " + m.payload.host + " 不可用，正在自动切换备用源…", "busy");
      } else if (m.type === "source") {
        el.progressFile.textContent = "模型源：" + m.payload;
      } else if (m.type === "loaded") {
        modelReady = true;
        setPill("模型已就绪", "ready");
        el.progressWrap.hidden = true;
        el.btnPreload.disabled = true;
        if (pendingJob) {
          setStatus("模型已就绪，开始识别…", "busy");
          lastTranscribeStart = Date.now();
          var copy1 = currentAudio.slice();
          worker.postMessage({
            type: "transcribe",
            id: pendingJob.id,
            audio: copy1,
            options: { language: el.langSelect.value },
          }, [copy1.buffer]);
        } else {
          setStatus("模型已就绪。现在上传音频或录音即可识别，之后无需再下载。", "ok");
        }
      } else if (m.type === "result") {
        renderResult(m.payload);
      } else if (m.type === "error") {
        setPill("加载失败", "");
        el.progressWrap.hidden = true;
        setStatus("出错了：" + m.payload, "err");
        if (pendingJob && pendingJob.reject) {
          pendingJob.reject(new Error(m.payload));
          pendingJob = null;
        }
      }
    };
    worker.onerror = function (err) {
      setPill("加载失败", "");
      setStatus("后台线程启动失败：" + (err.message || "请检查浏览器是否支持 ES Module Worker"), "err");
    };
  }

  /** 多声道转单声道 + 线性插值重采样到 16kHz */
  function toMono16k(buffer) {
    var ch = buffer.numberOfChannels;
    var len = buffer.length;
    var mono = new Float64Array(len);
    for (var c = 0; c < ch; c++) {
      var data = buffer.getChannelData(c);
      for (var i = 0; i < len; i++) mono[i] += data[i];
    }
    for (var j = 0; j < len; j++) mono[j] /= ch;

    if (buffer.sampleRate === TARGET_SR) return Float32Array.from(mono);
    var ratio = buffer.sampleRate / TARGET_SR;
    var n = Math.max(1, Math.round(len / ratio));
    var out = new Float32Array(n);
    for (var k = 0; k < n; k++) {
      var pos = k * ratio;
      var i0 = Math.floor(pos);
      var i1 = Math.min(i0 + 1, len - 1);
      var f = pos - i0;
      out[k] = mono[i0] * (1 - f) + mono[i1] * f;
    }
    return out;
  }

  function drawWave(signal, canvas) {
    var dpr = window.devicePixelRatio || 1;
    var w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr; canvas.height = h * dpr;
    var g = canvas.getContext("2d");
    g.scale(dpr, dpr);
    g.clearRect(0, 0, w, h);
    g.strokeStyle = "rgba(255,255,255,.12)"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke();
    var peak = 0;
    for (var i = 0; i < signal.length; i++) peak = Math.max(peak, Math.abs(signal[i]));
    if (peak < 1e-9) peak = 1;
    g.strokeStyle = "#22d3ee"; g.lineWidth = 1.2;
    g.beginPath();
    var step = Math.max(1, Math.floor(signal.length / (w * 2)));
    for (var x = 0; x < w; x++) {
      var idx = Math.floor(x / w * signal.length);
      var v = 0;
      for (var k = idx; k < Math.min(idx + step, signal.length); k++) v = Math.max(v, Math.abs(signal[k]));
      var amp = v / peak;
      g.moveTo(x, h / 2 - amp * (h / 2 - 5));
      g.lineTo(x, h / 2 + amp * (h / 2 - 5));
    }
    g.stroke();
  }

  function fmtTime(sec) {
    if (typeof sec !== "number" || !isFinite(sec)) return "--:--";
    var m = Math.floor(sec / 60), s = Math.floor(sec % 60);
    return (m < 10 ? "0" : "") + m + ":" + (s < 10 ? "0" : "") + s;
  }

  function fmtSrtTime(sec) {
    if (typeof sec !== "number" || !isFinite(sec)) sec = 0;
    var h = Math.floor(sec / 3600);
    var m = Math.floor((sec % 3600) / 60);
    var s = Math.floor(sec % 60);
    var ms = Math.round((sec - Math.floor(sec)) * 1000);
    function p(n, d) { return ("000" + n).slice(-d); }
    return p(h, 2) + ":" + p(m, 2) + ":" + p(s, 2) + "," + p(ms, 3);
  }

  function enableExports(enabled) {
    el.btnCopy.disabled = !enabled;
    el.btnTxt.disabled = !enabled;
    el.btnSrt.disabled = !enabled;
  }

  function renderResult(data) {
    var text = (data && data.text ? data.text : "").trim();
    el.resultEmpty.hidden = true;
    el.resultBody.hidden = false;
    el.transcript.value = text || "（未识别到语音内容，请换一段更清晰的音频）";
    enableExports(!!text);

    var elapsed = ((Date.now() - (lastTranscribeStart || Date.now())) / 1000).toFixed(1);
    el.resultStats.textContent = "音频时长 " + fmtTime(currentDuration) +
      " · 识别耗时 " + elapsed + " 秒 · 语言 " + (el.langSelect.value || "自动检测");

    el.chunks.innerHTML = "";
    var chunks = (data && data.chunks) ? data.chunks : [];
    chunks.forEach(function (c) {
      if (!c || !c.text || !c.text.trim()) return;
      var ts = c.timestamp || [];
      var row = document.createElement("div");
      row.className = "chunk";
      var t = document.createElement("span");
      t.className = "t";
      t.textContent = fmtTime(ts[0]) + " → " + fmtTime(ts[1]);
      var txt = document.createElement("span");
      txt.className = "c";
      txt.textContent = c.text.trim();
      row.appendChild(t); row.appendChild(txt);
      el.chunks.appendChild(row);
    });
    pendingJob = null;
    setStatus("识别完成，共 " + text.length + " 个字符。结果可编辑、复制或导出为字幕。", "ok");
  }

  function startTranscribe() {
    if (!currentAudio) return;
    if (!worker) initWorker();
    if (el.resultBody.hidden === false) {
      el.resultBody.hidden = true;
      el.resultEmpty.hidden = false;
      enableExports(false);
    }
    if (modelReady) {
      setStatus("正在识别…（首次识别需数十秒，请耐心等待）", "busy");
      lastTranscribeStart = Date.now();
      var copy2 = currentAudio.slice();
      worker.postMessage({
        type: "transcribe",
        id: ++jobSeq,
        audio: copy2,
        options: { language: el.langSelect.value },
      }, [copy2.buffer]);
    } else {
      setPill("正在加载模型", "busy");
      el.progressWrap.hidden = false;
      setStatus("首次使用需下载约 41 MB 模型权重，正在加载…", "busy");
      pendingJob = { id: ++jobSeq, start: Date.now() };
      worker.postMessage({ type: "load", id: pendingJob.id });
    }
  }

  async function handleBlob(blob) {
    if (!blob) return;
    if (blob.size > 80 * 1024 * 1024) {
      setStatus("文件太大（超过 80MB），请选更短的音频", "err");
      return;
    }
    try {
      setStatus("正在解码音频…", "busy");
      var ab = await blob.arrayBuffer();
      var buf = await getCtx().decodeAudioData(ab.slice(0));
      var duration = buf.duration;
      if (duration > MAX_SECONDS) {
        setStatus("音频超过 " + (MAX_SECONDS / 60) + " 分钟，请截取更短片段", "err");
        return;
      }
      var audio16k = toMono16k(buf);
      currentAudio = audio16k;
      currentBlob = blob;
      currentDuration = duration;

      if (audioUrl) URL.revokeObjectURL(audioUrl);
      audioUrl = URL.createObjectURL(blob);
      el.inputAudio.src = audioUrl;
      el.audioPreview.hidden = false;
      el.audioMeta.textContent = "时长 " + fmtTime(duration) + " · 原始采样率 " + buf.sampleRate + " Hz → 16 kHz 单声道";
      drawWave(audio16k, el.waveCanvas);
      startTranscribe();
    } catch (err) {
      console.error(err);
      setStatus("音频解码失败：" + (err && err.message ? err.message : "请换 wav / mp3 / m4a 等浏览器支持的格式"), "err");
    }
  }

  function handleFile(file) {
    if (!file) return;
    el.dropzone.querySelector(".dz-title").textContent = "已选择：" + file.name;
    handleBlob(file);
  }

  function stopRecording() {
    if (recorder && recorder.state !== "inactive") recorder.stop();
    if (recTimer) { clearInterval(recTimer); recTimer = null; }
    el.btnRecord.classList.remove("recording");
    el.btnRecord.textContent = "● 开始录音";
  }

  async function toggleRecord() {
    if (recorder && recorder.state === "recording") { stopRecording(); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("浏览器不支持录音，请上传音频文件（或换 Chrome / Edge）", "err");
      return;
    }
    try {
      setStatus("正在请求麦克风权限…", "busy");
      recStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      var mime = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
      recorder = new MediaRecorder(recStream, mime ? { mimeType: mime } : undefined);
      var chunks = [];
      recorder.ondataavailable = function (e) { if (e.data.size) chunks.push(e.data); };
      recorder.onstop = function () {
        var blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        handleBlob(blob);
        if (recStream) { recStream.getTracks().forEach(function (t) { t.stop(); }); recStream = null; }
      };
      recorder.start();
      recSeconds = 0;
      el.btnRecord.classList.add("recording");
      el.btnRecord.textContent = "■ 停止录音 (0s)";
      recTimer = setInterval(function () {
        recSeconds++;
        el.btnRecord.textContent = "■ 停止录音 (" + recSeconds + "s)";
        if (recSeconds >= MAX_RECORD_SECONDS) stopRecording();
      }, 1000);
      setStatus("录音中… 请说中文，最多 " + MAX_RECORD_SECONDS + " 秒，说完点停止", "busy");
    } catch (err) {
      setStatus("无法使用麦克风：" + (err && err.message ? err.message : "请检查权限设置；需 HTTPS 环境"), "err");
    }
  }

  function download(name, content) {
    var blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
  }

  function buildSrt() {
    var chunks = Array.from(el.chunks.children);
    if (!chunks.length) return "";
    return chunks.map(function (row, i) {
      var t = row.querySelector(".t").textContent.split("→");
      var text = row.querySelector(".c").textContent;
      function parse(s) {
        var parts = s.trim().split(":");
        return Number(parts[0]) * 60 + Number(parts[1]);
      }
      return (i + 1) + "\n" + fmtSrtTime(parse(t[0])) + " --> " + fmtSrtTime(parse(t[1])) + "\n" + text + "\n";
    }).join("\n");
  }

  function init() {
    bind();

    el.dropzone.addEventListener("click", function () { el.fileInput.click(); });
    el.fileInput.addEventListener("change", function (e) {
      handleFile(e.target.files && e.target.files[0]);
      e.target.value = "";
    });
    ["dragenter", "dragover"].forEach(function (ev) {
      el.dropzone.addEventListener(ev, function (e) { e.preventDefault(); el.dropzone.classList.add("dragover"); });
    });
    ["dragleave", "drop"].forEach(function (ev) {
      el.dropzone.addEventListener(ev, function (e) { e.preventDefault(); el.dropzone.classList.remove("dragover"); });
    });
    el.dropzone.addEventListener("drop", function (e) {
      handleFile(e.dataTransfer.files && e.dataTransfer.files[0]);
    });
    el.btnRecord.addEventListener("click", toggleRecord);
    el.btnPreload.addEventListener("click", function () {
      if (!worker) initWorker();
      setPill("正在加载模型", "busy");
      el.progressWrap.hidden = false;
      setStatus("正在下载 Whisper-tiny 模型（约 41 MB）…", "busy");
      worker.postMessage({ type: "load", id: ++jobSeq });
    });
    el.btnCopy.addEventListener("click", function () {
      var text = el.transcript.value;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { setStatus("已复制到剪贴板", "ok"); });
      } else {
        el.transcript.select();
        document.execCommand("copy");
        setStatus("已复制到剪贴板", "ok");
      }
    });
    el.btnTxt.addEventListener("click", function () {
      download("语音识别结果.txt", el.transcript.value);
    });
    el.btnSrt.addEventListener("click", function () {
      var srt = buildSrt();
      if (!srt) { setStatus("当前结果没有可用的时间戳分句", "err"); return; }
      download("语音识别字幕.srt", srt);
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
