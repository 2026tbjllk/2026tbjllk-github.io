/*
 * 元音识别在线交互界面
 * 依赖：assets/vowel-engine.js + assets/model.json
 * 音频全程在浏览器本地处理，不上传服务器。
 */
(function () {
  "use strict";

  var BASE = new URL(".", document.currentScript.src).href;
  var LABELS = { a: "啊", e: "诶", i: "衣", o: "哦", u: "乌" };
  var model = null;
  var audioCtx = null;
  var recorder = null;
  var recStream = null;
  var recTimer = null;
  var recSeconds = 0;
  var audioUrl = null;

  var el = {};
  function bind() {
    el.dropzone = document.getElementById("dropzone");
    el.fileInput = document.getElementById("file-input");
    el.btnRecord = document.getElementById("btn-record");
    el.btnRandom = document.getElementById("btn-random");
    el.demoChips = document.getElementById("demo-chips");
    el.status = document.getElementById("try-status");
    el.result = document.getElementById("try-result");
    el.resultVowel = document.getElementById("result-vowel");
    el.resultLabel = document.getElementById("result-label");
    el.resultConf = document.getElementById("result-conf");
    el.resultAudio = document.getElementById("result-audio");
    el.probBars = document.getElementById("prob-bars");
    el.waveCanvas = document.getElementById("wave-canvas");
    el.mfccCanvas = document.getElementById("mfcc-canvas");
  }

  function setStatus(text, cls) {
    el.status.textContent = text;
    el.status.className = "try-status" + (cls ? " " + cls : "");
  }

  function getCtx() {
    if (!audioCtx) {
      var AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
    }
    if (audioCtx.state === "suspended") audioCtx.resume();
    return audioCtx;
  }

  /** 多声道转单声道 */
  function toMono(buffer) {
    var ch = buffer.numberOfChannels;
    var len = buffer.length;
    if (ch === 1) return buffer.getChannelData(0);
    var out = new Float64Array(len);
    for (var c = 0; c < ch; c++) {
      var data = buffer.getChannelData(c);
      for (var i = 0; i < len; i++) out[i] += data[i];
    }
    for (var j = 0; j < len; j++) out[j] /= ch;
    return out;
  }

  /** 超过 3 秒的音频，自动截取能量最高的 0.6 秒窗口（避开静音与前后噪声） */
  function cropLoudest(signal, sr, maxSec) {
    var maxLen = Math.round(sr * maxSec);
    if (signal.length <= maxLen) return signal;
    var win = Math.round(sr * 0.6);
    var step = Math.round(sr * 0.1);
    var bestStart = 0, bestRms = -1;
    for (var s = 0; s + win <= signal.length; s += step) {
      var sum = 0;
      for (var i = s; i < s + win; i++) sum += signal[i] * signal[i];
      if (sum > bestRms) { bestRms = sum; bestStart = s; }
    }
    return signal.slice(bestStart, bestStart + win);
  }

  /** 画波形 */
  function drawWave(signal, canvas) {
    var dpr = window.devicePixelRatio || 1;
    var w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr; canvas.height = h * dpr;
    var g = canvas.getContext("2d");
    g.scale(dpr, dpr);
    g.clearRect(0, 0, w, h);
    g.strokeStyle = "#e5e7eb"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke();
    var peak = 0;
    for (var i = 0; i < signal.length; i++) peak = Math.max(peak, Math.abs(signal[i]));
    if (peak < 1e-9) peak = 1;
    g.strokeStyle = "#2563eb"; g.lineWidth = 1.4;
    g.beginPath();
    var step = Math.max(1, Math.floor(signal.length / (w * 2)));
    for (var x = 0; x < w; x++) {
      var idx = Math.floor(x / w * signal.length);
      var v = 0, cnt = 0;
      for (var k = idx; k < Math.min(idx + step, signal.length); k++) { v = Math.max(v, Math.abs(signal[k])); cnt++; }
      var amp = cnt ? v / peak : 0;
      g.moveTo(x, h / 2 - amp * (h / 2 - 6));
      g.lineTo(x, h / 2 + amp * (h / 2 - 6));
    }
    g.stroke();
  }

  /** viridis 近似色阶 */
  function viridis(t) {
    var stops = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
    t = Math.max(0, Math.min(1, t));
    var pos = t * (stops.length - 1);
    var i = Math.min(stops.length - 2, Math.floor(pos));
    var f = pos - i;
    var a = stops[i], b = stops[i + 1];
    return "rgb(" + Math.round(a[0] + (b[0] - a[0]) * f) + "," +
      Math.round(a[1] + (b[1] - a[1]) * f) + "," +
      Math.round(a[2] + (b[2] - a[2]) * f) + ")";
  }

  /** 画 MFCC 热力图（13 维 × 帧） */
  function drawMfcc(frames, canvas) {
    var dpr = window.devicePixelRatio || 1;
    var w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr; canvas.height = h * dpr;
    var g = canvas.getContext("2d");
    g.scale(dpr, dpr);
    g.clearRect(0, 0, w, h);
    if (!frames.length) return;
    var min = Infinity, max = -Infinity;
    for (var i = 0; i < frames.length; i++) {
      for (var j = 0; j < frames[i].length; j++) {
        if (frames[i][j] < min) min = frames[i][j];
        if (frames[i][j] > max) max = frames[i][j];
      }
    }
    var span = max - min || 1;
    var cw = w / frames.length, ch = h / frames[0].length;
    for (var f = 0; f < frames.length; f++) {
      for (var d = 0; d < frames[f].length; d++) {
        g.fillStyle = viridis((frames[f][d] - min) / span);
        g.fillRect(f * cw, (frames[f].length - 1 - d) * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }
  }

  /** 渲染识别结果 */
  function renderResult(res, frames, signal, blob) {
    var v = res.vowel;
    el.resultVowel.textContent = "/" + v + "/";
    el.resultLabel.textContent = "识别为「" + (LABELS[v] || v) + "」· 置信度";
    el.resultConf.textContent = (res.confidence * 100).toFixed(2) + "%";

    if (audioUrl) URL.revokeObjectURL(audioUrl);
    audioUrl = URL.createObjectURL(blob);
    el.resultAudio.src = audioUrl;

    el.probBars.innerHTML = "";
    for (var i = 0; i < res.probs.length; i++) {
      var name = model.classes[i], pct = res.probs[i] * 100;
      var row = document.createElement("div");
      row.className = "prob-row" + (i === res.index ? " top" : "");
      row.innerHTML = '<span class="p-name">/' + name + "/ " + (LABELS[name] || "") + '</span>' +
        '<div class="p-track"><div class="p-fill" style="width:' + Math.max(pct, 0.5).toFixed(2) + '%"></div></div>' +
        '<span class="p-val">' + pct.toFixed(2) + "%</span>";
      el.probBars.appendChild(row);
    }

    el.result.hidden = false;
    drawWave(signal, el.waveCanvas);
    drawMfcc(frames, el.mfccCanvas);
    setStatus("识别完成：/" + v + "/（" + (LABELS[v] || "") + "），置信度 " + (res.confidence * 100).toFixed(2) + "%", "ok");
  }

  /** 核心：ArrayBuffer -> 解码 -> 重采样 -> 识别 -> 渲染 */
  async function handleAudioBuffer(arrayBuffer, blob) {
    if (!model) { setStatus("模型还没加载好，请稍等…", "error"); return; }
    try {
      setStatus("正在解码并提取 MFCC 特征…", "busy");
      var buf = await getCtx().decodeAudioData(arrayBuffer.slice(0));
      var sig = cropLoudest(toMono(buf), buf.sampleRate, 3);
      if (sig.length < 400) {
        setStatus("音频太短了，请录一个 0.3～2 秒的清晰元音", "error");
        return;
      }
      var sig16k = window.VowelEngine.resample(sig, buf.sampleRate, model.params.sr);
      var frames = window.VowelEngine.extractMfccFrames(sig16k, model.params);
      var res = window.VowelEngine.predictFromSamples(sig16k, model);
      renderResult(res, frames, sig, blob);
    } catch (err) {
      console.error(err);
      setStatus("解码失败：" + (err && err.message ? err.message : "请换一个浏览器支持的音频格式（wav / mp3 / m4a / ogg）"), "error");
    }
  }

  function handleFile(file) {
    if (!file) return;
    if (file.size > 20 * 1024 * 1024) {
      setStatus("文件太大（超过 20MB），请选短一点的音频", "error");
      return;
    }
    file.arrayBuffer().then(function (ab) { return handleAudioBuffer(ab, file); });
  }

  function buildDemoChips() {
    el.demoChips.innerHTML = "";
    model.classes.forEach(function (v) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "demo-chip";
      b.textContent = "试听并识别 /" + v + "/";
      b.onclick = function () { runDemo(v); };
      el.demoChips.appendChild(b);
    });
  }

  async function runDemo(v) {
    if (!model) return;
    setStatus("正在加载样例 /" + v + "/ …", "busy");
    try {
      var resp = await fetch(BASE + "audio/demo_" + v + ".wav");
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      var blob = await resp.blob();
      handleAudioBuffer(await blob.arrayBuffer(), blob);
    } catch (err) {
      setStatus("样例加载失败：" + err.message, "error");
    }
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
      setStatus("当前浏览器不支持麦克风录音，请用上传文件方式（或换 Chrome / Edge）", "error");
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
        handleAudioBuffer(blob.arrayBuffer(), blob);
        if (recStream) { recStream.getTracks().forEach(function (t) { t.stop(); }); recStream = null; }
      };
      recorder.start();
      recSeconds = 0;
      el.btnRecord.classList.add("recording");
      el.btnRecord.textContent = "■ 停止录音 (0s)";
      recTimer = setInterval(function () {
        recSeconds++;
        el.btnRecord.textContent = "■ 停止录音 (" + recSeconds + "s)";
        if (recSeconds >= 8) stopRecording();
      }, 1000);
      setStatus("录音中… 请对着麦克风发一个清晰的「啊 / 诶 / 衣 / 哦 / 乌」长音，最多 8 秒", "busy");
    } catch (err) {
      setStatus("无法使用麦克风：" + (err && err.message ? err.message : "请检查浏览器权限设置；GitHub Pages 需 HTTPS 才能录音"), "error");
    }
  }

  function init() {
    bind();
    if (!window.VowelEngine || !document.getElementById("try")) return;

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
    el.btnRandom.addEventListener("click", function () {
      var c = model.classes;
      runDemo(c[Math.floor(Math.random() * c.length)]);
    });

    setStatus("正在加载训练好的模型权重…", "busy");
    fetch(BASE + "model.json")
      .then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
      .then(function (m) {
        model = m;
        buildDemoChips();
        setStatus("模型就绪（测试集准确率 " + (m.metrics.test_acc * 100).toFixed(0) + "%）。上传音频、录音，或点下面的样例立刻试一试。");
      })
      .catch(function (err) {
        setStatus("模型加载失败：" + err.message + "（请确认 assets/model.json 已上传）", "error");
      });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
