/*
 * 声音识别与回应 MLP · 页面交互与可视化
 * 纯前端：加载 assets/model.json，用 CommandEngine 做 MFCC + MLP 推理
 * 识别到笑声/哭声等类别后，按 model.replies 触发文字与音效回应
 */
(function () {
  "use strict";

  var E = window.CommandEngine;
  var model = null;
  var audioCtx = null;
  var audioUrl = null;
  var recorder = null;
  var recStream = null;
  var recTimer = null;
  var recStart = 0;

  var el = {};
  ["model-pill", "meta-acc", "meta-test", "kv-acc", "kv-size", "kv-count", "status",
   "dropzone", "file-input", "btn-record", "rec-timer", "demo-chips",
   "result-empty", "result-body", "result-command", "result-conf", "prob-bars",
   "wave-canvas", "mfcc-canvas", "net-canvas", "result-audio", "window-note",
   "layer-stats", "reply-box", "reply-tag", "reply-text", "reply-note", "reply-audio",
   "reply-audio-note", "btn-reply-play", "btn-reply-download", "auto-reply"].forEach(function (id) {
    el[id.replace(/-([a-z])/g, function (_, c) { return c.toUpperCase(); })] = document.getElementById(id);
  });

  function setStatus(text, cls) {
    el.status.textContent = text;
    el.status.className = "status" + (cls ? " " + cls : "");
  }

  function getCtx() {
    if (!audioCtx) {
      var AC = window.AudioContext || window.webkitAudioContext;
      // 直接从 16kHz 解码，与训练端 PyAV 的 16kHz 重采样保持一致，避免二次插值误差
      try { audioCtx = new AC({ sampleRate: 16000 }); }
      catch (e) { audioCtx = new AC(); }
    }
    if (audioCtx.state === "suspended") audioCtx.resume();
    return audioCtx;
  }

  /** 解码任意浏览器支持的音频格式 -> 单声道 Float32Array + 采样率 */
  async function decodeBlob(blob) {
    var arr = await blob.arrayBuffer();
    var buf = await getCtx().decodeAudioData(arr.slice(0));
    var ch = buf.numberOfChannels;
    var n = buf.length;
    var out = new Float32Array(n);
    for (var c = 0; c < ch; c++) {
      var d = buf.getChannelData(c);
      for (var i = 0; i < n; i++) out[i] += d[i] / ch;
    }
    return { signal: out, sr: buf.sampleRate };
  }

  function setAudioSource(blob) {
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    audioUrl = URL.createObjectURL(blob);
    el.resultAudio.src = audioUrl;
  }

  /* ---------- 可视化 ---------- */

  function drawWave(signal, canvas) {
    var ctx = canvas.getContext("2d");
    var W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "rgba(0,0,0,.28)";
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = "rgba(255,255,255,.08)";
    ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();

    var step = Math.max(1, Math.floor(signal.length / W));
    var grad = ctx.createLinearGradient(0, 0, W, 0);
    grad.addColorStop(0, "#22d3ee");
    grad.addColorStop(1, "#a78bfa");
    ctx.strokeStyle = grad;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (var x = 0; x < W; x++) {
      var lo = 0, hi = 0;
      var start = x * step;
      for (var j = 0; j < step && start + j < signal.length; j++) {
        var v = signal[start + j];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      var y1 = H / 2 - hi * (H / 2 - 6);
      var y2 = H / 2 - lo * (H / 2 - 6);
      ctx.moveTo(x + 0.5, y1);
      ctx.lineTo(x + 0.5, Math.max(y2, y1 + 1));
    }
    ctx.stroke();
  }

  function heatColor(t) {
    t = Math.max(0, Math.min(1, t));
    // 深蓝 -> 青 -> 亮黄
    var r, g, b;
    if (t < 0.5) {
      var k = t / 0.5;
      r = Math.round(8 + 26 * k);
      g = Math.round(24 + 187 * k);
      b = Math.round(60 + 178 * k);
    } else {
      var k2 = (t - 0.5) / 0.5;
      r = Math.round(34 + 217 * k2);
      g = Math.round(211 + 20 * k2);
      b = Math.round(238 - 190 * k2);
    }
    return "rgb(" + r + "," + g + "," + b + ")";
  }

  function drawMfcc(frames, canvas) {
    var ctx = canvas.getContext("2d");
    var W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "rgba(0,0,0,.28)";
    ctx.fillRect(0, 0, W, H);
    if (!frames || !frames.length) return;

    var dim = frames[0].length;
    var lo = Infinity, hi = -Infinity;
    for (var i = 0; i < frames.length; i++) {
      for (var d = 0; d < dim; d++) {
        if (frames[i][d] < lo) lo = frames[i][d];
        if (frames[i][d] > hi) hi = frames[i][d];
      }
    }
    var span = Math.max(1e-6, hi - lo);
    var cw = W / frames.length;
    var ch = H / dim;
    for (var f = 0; f < frames.length; f++) {
      for (var k = 0; k < dim; k++) {
        ctx.fillStyle = heatColor((frames[f][k] - lo) / span);
        ctx.fillRect(f * cw, H - (k + 1) * ch, Math.max(1, cw + 0.5), Math.max(1, ch + 0.5));
      }
    }
  }

  function actColor(v, scale) {
    var t = Math.max(0, Math.min(1, v / (scale || 1)));
    return heatColor(0.12 + 0.88 * t);
  }

  function drawNetwork(acts, classes, probs, canvas) {
    var ctx = canvas.getContext("2d");
    var W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "rgba(0,0,0,.28)";
    ctx.fillRect(0, 0, W, H);
    if (!acts || !acts.length) return;

    var padX = 70, padY = 34;
    var L = acts.length;
    var pos = [];
    for (var l = 0; l < L; l++) {
      var n = acts[l].values.length;
      var x = padX + (W - padX * 2) * l / (L - 1);
      var ys = [];
      for (var i = 0; i < n; i++) ys.push(padY + (H - padY * 2) * (n === 1 ? 0.5 : i / (n - 1)));
      pos.push({ x: x, ys: ys });
    }

    // 连接线（低透明度）
    ctx.lineWidth = 0.6;
    ctx.strokeStyle = "rgba(120,160,220,.10)";
    for (var l2 = 0; l2 < L - 1; l2++) {
      var A = pos[l2], B = pos[l2 + 1];
      for (var a = 0; a < A.ys.length; a++) {
        for (var b = 0; b < B.ys.length; b++) {
          ctx.beginPath();
          ctx.moveTo(A.x, A.ys[a]);
          ctx.lineTo(B.x, B.ys[b]);
          ctx.stroke();
        }
      }
    }

    // 节点与层标注
    for (var l3 = 0; l3 < L; l3++) {
      var P = pos[l3], vals = acts[l3].values;
      var maxV = 0;
      for (var q = 0; q < vals.length; q++) {
        var vv = l3 === L - 1 ? vals[q] : Math.abs(vals[q]);
        if (vv > maxV) maxV = vv;
      }
      if (maxV < 1e-9) maxV = 1;
      var rad = l3 === L - 1 ? 8 : (l3 === 0 ? 3.4 : 4.2);
      for (var u = 0; u < vals.length; u++) {
        var val = l3 === L - 1 ? vals[u] : Math.abs(vals[u]);
        ctx.fillStyle = actColor(val, maxV);
        ctx.beginPath();
        ctx.arc(P.x, P.ys[u], rad, 0, Math.PI * 2);
        ctx.fill();
        if (l3 === L - 1) {
          ctx.fillStyle = "#e8ecf5";
          ctx.font = "bold 13px 'PingFang SC','Microsoft YaHei',sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(classes[u] + " " + (probs[u] * 100).toFixed(0) + "%", P.x + 14, P.ys[u]);
        }
      }
      ctx.fillStyle = "#6b7690";
      ctx.font = "11px 'PingFang SC','Microsoft YaHei',sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(acts[l3].name, P.x, H - 6);
    }
  }

  function renderLayerStats(acts) {
    var html = "";
    for (var i = 0; i < acts.length; i++) {
      var vals = acts[i].values;
      var maxV = 0, sum = 0, active = 0;
      for (var j = 0; j < vals.length; j++) {
        var v = Math.abs(vals[j]);
        if (v > maxV) maxV = v;
        sum += v;
        if (v > 0.01) active++;
      }
      var extra = i === acts.length - 1
        ? "最高概率 " + (maxV * 100).toFixed(2) + "%"
        : "活跃神经元 " + active + "/" + vals.length + " · 最大激活 " + maxV.toFixed(2);
      html += '<div class="layer-stat"><div class="layer-stat-title">' + acts[i].name +
        '</div><div class="layer-stat-meta">' + extra + ' · 平均 ' + (sum / vals.length).toFixed(2) + '</div></div>';
    }
    el.layerStats.innerHTML = html;
  }

  function renderProbBars(probs, cls) {
    var names = model.classes;
    var html = "";
    for (var i = 0; i < names.length; i++) {
      var pct = (probs[i] * 100).toFixed(2);
      html += '<div class="prob-row' + (i === cls ? " top" : "") + '">' +
        '<span class="prob-name">' + names[i] + '</span>' +
        '<div class="prob-track"><div class="prob-fill" style="width:' + Math.max(0.8, probs[i] * 100) + '%"></div></div>' +
        '<span class="prob-val">' + pct + '%</span></div>';
    }
    el.probBars.innerHTML = html;
  }

  var currentReply = null;
  var currentReplyBlob = null;
  var replyUrl = null;
  var inputName = "audio";
  var lastJoke = -1, lastComfort = -1;

  function pickIndex(len, remember) {
    if (len <= 1) return 0;
    var i = Math.floor(Math.random() * len);
    if (i === remember) i = (i + 1) % len;
    return i;
  }

  function getReply(command) {
    var raw = (model.replies || {})[command];
    if (!raw) return { mode: "text", text: "已识别到「" + command + "」", tone: "normal" };
    if (raw.mode === "joke") {
      var jokes = raw.jokes || [raw.text || "哈哈哈，被你逗笑了～"];
      lastJoke = pickIndex(jokes.length, lastJoke);
      return { mode: "joke", text: jokes[lastJoke], tone: "cheerful", tag: "◈ 回你一个冷笑话" };
    }
    if (raw.mode === "comfort") {
      var texts = raw.texts || [raw.text || "别难过，我陪着你。"];
      lastComfort = pickIndex(texts.length, lastComfort);
      return { mode: "comfort", text: texts[lastComfort], tone: "gentle", tag: "◈ 温柔安慰" };
    }
    return raw;
  }

  function pickVoice(gentle) {
    if (!("speechSynthesis" in window)) return null;
    var vs = window.speechSynthesis.getVoices() || [];
    var zh = vs.filter(function (v) { return /zh|cmn/i.test(v.lang || ""); });
    if (!zh.length) return null;
    if (gentle) {
      for (var i = 0; i < zh.length; i++) {
        if (/Xiaoxiao|Xiaoyi|Tingting|Mei|Female|女|Huihui|Yaoyao/i.test(zh[i].name || "")) return zh[i];
      }
    }
    return zh[0];
  }

  function speakTTS(text, tone) {
    if (!("speechSynthesis" in window) || !text) return false;
    try {
      window.speechSynthesis.cancel();
      var u = new SpeechSynthesisUtterance(text);
      u.lang = "zh-CN";
      var v = pickVoice(tone === "gentle");
      if (v) u.voice = v;
      if (tone === "gentle") { u.rate = 0.82; u.pitch = 0.9; u.volume = 0.9; }
      else if (tone === "cheerful") { u.rate = 1.06; u.pitch = 1.12; }
      else { u.rate = 1.0; u.pitch = 1.0; }
      window.speechSynthesis.speak(u);
      return true;
    } catch (e) {
      return false;
    }
  }

  function playReply(reply, blob) {
    if (!reply) return;
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    try { el.replyAudio.pause(); } catch (e) {}
    if (reply.mode === "copy") {
      if (blob) {
        el.replyAudio.play().catch(function () {});
      }
    } else if (reply.audio) {
      var a = new Audio("assets/audio/" + reply.audio);
      var p = a.play();
      if (p && p.catch) p.catch(function () {});
    } else if (reply.text) {
      if (!speakTTS(reply.text, reply.tone)) {
        setStatus("当前浏览器不支持语音朗读，可直接查看回应文字。", "ok");
      }
    }
  }

  function setReplyAudio(blob, filename) {
    if (replyUrl) URL.revokeObjectURL(replyUrl);
    replyUrl = null;
    currentReplyBlob = blob;
    if (!blob) {
      el.replyAudio.hidden = true;
      el.replyAudio.removeAttribute("src");
      el.btnReplyDownload.hidden = true;
      return;
    }
    replyUrl = URL.createObjectURL(blob);
    el.replyAudio.src = replyUrl;
    el.replyAudio.hidden = false;
    el.btnReplyDownload.hidden = false;
    var safe = (filename || "audio").replace(/[\\/:*?"<>|]/g, "_");
    el.btnReplyDownload.setAttribute("download", "复制输出_" + safe);
  }

  function renderReply(res, blob, autoPlay) {
    currentReply = getReply(res.command);
    el.replyBox.hidden = false;
    el.replyBox.className = "reply-box" +
      (res.command === "笑声" ? " laugh" : res.command === "哭声" ? " cry" :
       res.command === "音乐" ? " music" : "");
    el.replyTag.textContent = currentReply.tag || "◈ 系统的回应";
    el.replyText.textContent = currentReply.text;

    if (currentReply.mode === "copy") {
      setReplyAudio(blob, inputName);
      el.replyNote.textContent = res.confidence < 0.5 ? "置信度较低，仅供参考" : "原样复制输出";
      el.replyAudioNote.textContent = "输入音频已完整复制，可直接回放或下载";
      el.btnReplyPlay.textContent = "▶ 重新播放这段音频";
      el.btnReplyPlay.hidden = true;
    } else {
      setReplyAudio(null);
      el.replyNote.textContent = res.confidence < 0.5 ? "置信度较低，仅供参考" : "";
      el.btnReplyPlay.hidden = false;
      if (currentReply.mode === "joke") {
        el.replyAudioNote.textContent = "冷笑话库随机抽取 · 自动用轻快语气朗读";
        el.btnReplyPlay.textContent = "🔊 再讲一个冷笑话";
      } else if (currentReply.mode === "comfort") {
        el.replyAudioNote.textContent = "温柔语气朗读（浏览器本地语音合成）";
        el.btnReplyPlay.textContent = "🔊 再安慰我一次";
      } else if (currentReply.audio) {
        el.replyAudioNote.textContent = "回应音效：" + res.command + "真实录音";
        el.btnReplyPlay.textContent = "▶ 播放回应音效";
      } else {
        el.replyAudioNote.textContent = "文字回应（点击按钮可用浏览器语音朗读）";
        el.btnReplyPlay.textContent = "▶ 朗读回应";
      }
    }
    if (autoPlay && el.autoReply.checked) playReply(currentReply, blob);
  }

  function renderResult(res, blob, autoPlay) {
    el.resultEmpty.hidden = true;
    el.resultBody.hidden = false;
    el.resultCommand.textContent = res.command;
    el.resultConf.textContent = (res.confidence * 100).toFixed(2) + "%";
    renderProbBars(res.probs, res.index);
    renderReply(res, blob, autoPlay);
    drawWave(res.usedSegment, el.waveCanvas);
    drawMfcc(res.mfccFrames, el.mfccCanvas);
    drawNetwork(res.activations, model.classes, res.probs, el.netCanvas);
    renderLayerStats(res.activations);
    el.windowNote.hidden = !res.windowed;
    if (blob) setAudioSource(blob);
  }

  async function handleAudioBlob(blob, label, autoPlay) {
    if (!model) return null;
    try {
      setStatus("正在提取 MFCC 并运行 MLP 前向传播…", "busy");
      var decoded = await decodeBlob(blob);
      var res = E.predict(decoded.signal, decoded.sr, model);
      renderResult(res, blob, autoPlay !== false);
      setStatus("识别完成：「" + res.command + "」，置信度 " + (res.confidence * 100).toFixed(2) +
        "%（" + label + "，时长 " + (decoded.signal.length / decoded.sr).toFixed(2) + "s）", "ok");
      return res;
    } catch (err) {
      setStatus("识别失败：" + (err && err.message ? err.message : String(err)), "err");
      return null;
    }
  }

  async function loadDemo(word, idx) {
    try {
      setStatus("加载样例「" + word + "」…", "busy");
      var r = await fetch("assets/audio/" + model.demos[word]);
      if (!r.ok) throw new Error("样例音频不存在");
      var blob = await r.blob();
      inputName = word + "_样例.wav";
      var res = await handleAudioBlob(blob, "典型样例", true);
      // 指令词样例先播输入；笑声/哭声/音乐由回应卡片自动播报或复制输出
      if (res && currentReply && currentReply.mode === "text") {
        el.resultAudio.play().catch(function () {});
      }
    } catch (err) {
      setStatus("样例加载失败：" + err.message, "err");
    }
  }

  /* ---------- 录音 ---------- */

  async function startRecord() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("当前浏览器不支持麦克风录音，请改用上传音频。", "err");
      return;
    }
    try {
      recStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (e) {
      setStatus("无法访问麦克风：" + (e.message || "请检查权限"), "err");
      return;
    }
    var mime = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
    recorder = new MediaRecorder(recStream, mime ? { mimeType: mime } : undefined);
    var chunks = [];
    recorder.ondataavailable = function (e) { if (e.data && e.data.size) chunks.push(e.data); };
    recorder.onstop = function () {
      clearInterval(recTimer);
      if (recStream) recStream.getTracks().forEach(function (t) { t.stop(); });
      el.btnRecord.textContent = "● 开始录音";
      el.btnRecord.classList.remove("recording");
      el.recTimer.textContent = "最多 8 秒";
      var blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
      if (blob.size > 0) handleAudioBlob(blob, "麦克风录音");
      else setStatus("没有录到音频，请重试。", "err");
    };
    recorder.start();
    recStart = Date.now();
    el.btnRecord.textContent = "■ 停止录音";
    el.btnRecord.classList.add("recording");
    inputName = "录音.wav";
    setStatus("录音中…请清晰说一个指令词、笑一声、哭一声，或哼一段音乐（最多 8 秒）", "busy");
    recTimer = setInterval(function () {
      var s = (Date.now() - recStart) / 1000;
      el.recTimer.textContent = s.toFixed(1) + "s / 8s";
      if (s >= 8 && recorder && recorder.state !== "inactive") recorder.stop();
    }, 100);
  }

  function stopRecord() {
    if (recorder && recorder.state !== "inactive") recorder.stop();
  }

  /* ---------- 初始化 ---------- */

  function bind() {
    el.dropzone.addEventListener("click", function () { el.fileInput.click(); });
    el.dropzone.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.fileInput.click(); }
    });
    el.fileInput.addEventListener("change", function (e) {
      var f = e.target.files && e.target.files[0];
      if (f) { inputName = f.name; handleAudioBlob(f, f.name); }
      e.target.value = "";
    });
    ["dragenter", "dragover"].forEach(function (ev) {
      el.dropzone.addEventListener(ev, function (e) {
        e.preventDefault(); el.dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach(function (ev) {
      el.dropzone.addEventListener(ev, function (e) {
        e.preventDefault(); el.dropzone.classList.remove("dragover");
      });
    });
    el.dropzone.addEventListener("drop", function (e) {
      var f = e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) { inputName = f.name; handleAudioBlob(f, f.name); }
    });
    el.btnRecord.addEventListener("click", function () {
      if (recorder && recorder.state === "recording") stopRecord();
      else startRecord();
    });
    el.btnReplyPlay.addEventListener("click", function () {
      if (currentReply && currentReply.mode === "joke") currentReply = getReply("笑声");
      else if (currentReply && currentReply.mode === "comfort") currentReply = getReply("哭声");
      el.replyText.textContent = currentReply ? currentReply.text : "";
      playReply(currentReply, currentReplyBlob);
    });
    el.btnReplyDownload.addEventListener("click", function () {
      if (!currentReplyBlob || !replyUrl) return;
      var a = document.createElement("a");
      a.href = replyUrl;
      a.download = "复制输出_" + (inputName || "audio").replace(/[\\/:*?"<>|]/g, "_");
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    });
  }

  async function init() {
    bind();
    try {
      var r = await fetch("assets/model.json");
      if (!r.ok) throw new Error("HTTP " + r.status);
      model = await r.json();
      var m = model.metrics || {};
      el.modelPill.textContent = "模型已就绪 · " + model.arch.join("→");
      el.modelPill.className = "pill ready";
      el.metaAcc.textContent = "◈ 训练准确率：" + (m.train_acc * 100).toFixed(1) + "%";
      el.metaTest.textContent = "◈ 留出集测试：" + (m.test_acc * 100).toFixed(1) + "%";
      el.kvCount.textContent = (m.n_train || "—") + " / " + (m.n_test || "—") + "（跨音色 + 跨录音）";
      el.kvAcc.textContent = "训练 " + (m.train_acc * 100).toFixed(1) + "% · 留出集 " + (m.test_acc * 100).toFixed(1) + "%";
      el.kvSize.textContent = "约 " + Math.round(JSON.stringify(model).length / 1024) + " KB";
      setStatus("模型已就绪（" + model.arch.join(" → ") + "）。笑一声回冷笑话、哭一声温柔安慰、上传音乐则原样复制输出。", "ok");

      // 样例按钮
      el.demoChips.innerHTML = model.classes.map(function (w, i) {
        return '<button type="button" class="chip" data-i="' + i + '">' + w + '<small>▶</small></button>';
      }).join("");
      el.demoChips.addEventListener("click", function (e) {
        var btn = e.target.closest(".chip");
        if (!btn) return;
        var i = parseInt(btn.dataset.i, 10);
        loadDemo(model.classes[i], i);
      });

      // 识别前先画网络骨架（78 → 64 → 32 → 8）
      var sizes = model.arch || [model.params.feature_dim].concat(model.weights.map(function (l) { return l.b.length; }));
      drawNetwork(sizes.map(function (n, i) {
        return { name: "层 " + (i + 1) + " · " + n + " 神经元", values: new Array(n).fill(0) };
      }), model.classes, model.classes.map(function () { return 0; }), el.netCanvas);
    } catch (err) {
      el.modelPill.textContent = "加载失败";
      el.modelPill.className = "pill err";
      setStatus("模型加载失败：" + err.message + "（请确认 assets/model.json 已上传）", "err");
    }
  }

  init();
})();
