/*
 * 声音识别与回应 MLP 引擎（浏览器端纯 JS）
 * ========================================
 * 与 train_respond.py 完全一致：
 *   预加重 -> 分帧(25ms/10ms) -> 汉明窗(2πn/N) -> 400点DFT功率谱
 *   -> 26个Mel三角滤波器 -> log -> DCT-II(ortho) 取13维
 *   -> 78维特征[全局均值13 + 全局标准差13 + 前半均值13 + 后半均值13 + delta均值13 + delta标准差13]
 *   -> 两级级联 MLP：第一级 78-32-2 判断音乐/非音乐，第二级 78-64-32-7 细分 7 类
 *   -> 最终概率 = 第二级 × (1 - 音乐概率)，音乐类概率 = 音乐门控概率
 * 同时输出逐层激活供网络结构可视化。无后端、无外部依赖。
 */
(function (root) {
  "use strict";

  var PI = Math.PI;

  function hzToMel(hz) { return 2595 * Math.log10(1 + hz / 700); }
  function melToHz(mel) { return 700 * (Math.pow(10, mel / 2595) - 1); }

  function resample(signal, srcSr, dstSr) {
    if (srcSr === dstSr) return signal;
    var ratio = srcSr / dstSr;
    var n = Math.max(1, Math.round(signal.length / ratio));
    var out = new Float64Array(n);
    for (var i = 0; i < n; i++) {
      var p = i * ratio;
      var i0 = Math.floor(p);
      var i1 = Math.min(i0 + 1, signal.length - 1);
      var f = p - i0;
      out[i] = signal[i0] * (1 - f) + signal[i1] * f;
    }
    return out;
  }

  /** 与 Python trim_silence 对齐：裁首尾静音，前后补 40ms */
  function trimSilence(signal, sr, padMs) {
    var peak = 0;
    for (var i = 0; i < signal.length; i++) {
      var a = Math.abs(signal[i]);
      if (a > peak) peak = a;
    }
    if (peak < 1e-8) return signal;
    var thr = Math.max(0.008, peak * 0.03);
    var lo = -1, hi = -1;
    for (var k = 0; k < signal.length; k++) {
      if (Math.abs(signal[k]) > thr) {
        if (lo < 0) lo = k;
        hi = k;
      }
    }
    if (lo < 0) return signal;
    var pad = Math.round(sr * (padMs == null ? 40 : padMs) / 1000);
    lo = Math.max(0, lo - pad);
    hi = Math.min(signal.length, hi + 1 + pad);
    return signal.subarray ? signal.subarray(lo, hi) : signal.slice(lo, hi);
  }

  function buildTables(p) {
    var nFft = p.n_fft;
    var nBins = nFft / 2 + 1;
    var frameLen = nFft;
    var nFilters = p.n_filters;
    var nMfcc = p.n_mfcc;

    var hamming = new Float64Array(frameLen);
    for (var n = 0; n < frameLen; n++) {
      hamming[n] = 0.54 - 0.46 * Math.cos(2 * PI * n / frameLen);
    }

    var cosT = new Float64Array(nBins * frameLen);
    var sinT = new Float64Array(nBins * frameLen);
    for (var k = 0; k < nBins; k++) {
      for (var t = 0; t < frameLen; t++) {
        var ang = -2 * PI * k * t / nFft;
        cosT[k * frameLen + t] = Math.cos(ang);
        sinT[k * frameLen + t] = Math.sin(ang);
      }
    }

    var melPts = new Float64Array(nFilters + 2);
    var hzPts = new Float64Array(nFilters + 2);
    var bins = new Int32Array(nFilters + 2);
    for (var m = 0; m < nFilters + 2; m++) {
      melPts[m] = hzToMel(0) + (hzToMel(p.sr / 2) - hzToMel(0)) * m / (nFilters + 1);
      hzPts[m] = melToHz(melPts[m]);
      bins[m] = Math.floor(nFft * hzPts[m] / p.sr);
    }
    var fb = new Float64Array(nFilters * nBins);
    for (var f = 1; f <= nFilters; f++) {
      var left = bins[f - 1], center = bins[f], right = bins[f + 1];
      var row = (f - 1) * nBins;
      if (center > left) {
        for (var k1 = left; k1 < Math.min(center, nBins); k1++) {
          fb[row + k1] = (k1 - left) / (center - left);
        }
      }
      if (right > center) {
        for (var k2 = center; k2 < Math.min(right, nBins); k2++) {
          fb[row + k2] = (right - k2) / (right - center);
        }
      }
      var sumRow = 0;
      for (var s = 0; s < nBins; s++) sumRow += fb[row + s];
      if (sumRow === 0 && center < nBins) fb[row + center] = 1.0;
    }

    var dctCos = new Float64Array(nMfcc * nFilters);
    var dctScale = new Float64Array(nMfcc);
    for (var d = 0; d < nMfcc; d++) {
      dctScale[d] = 2 * Math.sqrt(d === 0 ? 1 / (4 * nFilters) : 1 / (2 * nFilters));
      for (var j = 0; j < nFilters; j++) {
        dctCos[d * nFilters + j] = Math.cos(PI * d * (2 * j + 1) / (2 * nFilters));
      }
    }
    return { hamming: hamming, cosT: cosT, sinT: sinT, fb: fb, dctCos: dctCos, dctScale: dctScale };
  }

  var tableCache = {};

  function extractMfccFrames(signal, params) {
    var p = params;
    var nFft = p.n_fft, frameStep = p.frame_step, nBins = nFft / 2 + 1;
    var T = tableCache[p.sr] || (tableCache[p.sr] = buildTables(p));

    var emph = new Float64Array(signal.length);
    if (signal.length > 0) {
      emph[0] = signal[0];
      for (var i = 1; i < signal.length; i++) {
        emph[i] = signal[i] - p.pre_emphasis * signal[i - 1];
      }
    }
    var padded = emph;
    if (emph.length < nFft) {
      padded = new Float64Array(nFft);
      padded.set(emph);
    }
    var nFrames = 1 + Math.floor((padded.length - nFft) / frameStep);
    var mfcc = [];

    for (var fr = 0; fr < nFrames; fr++) {
      var off = fr * frameStep;
      var win = new Float64Array(nFft);
      for (var n = 0; n < nFft; n++) win[n] = padded[off + n] * T.hamming[n];

      var power = new Float64Array(nBins);
      for (var k = 0; k < nBins; k++) {
        var re = 0, im = 0, base = k * nFft;
        for (var t = 0; t < nFft; t++) {
          var v = win[t];
          re += v * T.cosT[base + t];
          im += v * T.sinT[base + t];
        }
        power[k] = re * re + im * im;
      }
      var melE = new Float64Array(p.n_filters);
      for (var m = 0; m < p.n_filters; m++) {
        var acc = 0, row = m * nBins;
        for (var b = 0; b < nBins; b++) acc += power[b] * T.fb[row + b];
        melE[m] = Math.log(Math.max(acc, 1e-10));
      }
      var coeffs = new Float64Array(p.n_mfcc);
      for (var d = 0; d < p.n_mfcc; d++) {
        var s = 0, drow = d * p.n_filters;
        for (var j = 0; j < p.n_filters; j++) s += melE[j] * T.dctCos[drow + j];
        coeffs[d] = s * T.dctScale[d];
      }
      mfcc.push(Array.from(coeffs));
    }
    return mfcc;
  }

  /** 一阶差分 delta MFCC（K=2，边界 clip），与 Python delta_mfcc 一致 */
  function deltaMfcc(frames, K) {
    var n = frames.length, dim = frames[0].length;
    K = K || 2;
    var den = 0;
    for (var k = 1; k <= K; k++) den += 2 * k * k;
    var out = [];
    for (var t = 0; t < n; t++) {
      var row = new Float64Array(dim);
      for (var kk = 1; kk <= K; kk++) {
        var hi = frames[Math.min(n - 1, t + kk)];
        var lo = frames[Math.max(0, t - kk)];
        for (var d = 0; d < dim; d++) row[d] += kk * (hi[d] - lo[d]);
      }
      for (var q = 0; q < dim; q++) row[q] /= den;
      out.push(row);
    }
    return out;
  }

  /** 78 维特征：4 组 MFCC 统计 + 2 组 delta 统计 */
  function extractFeature(signal, params) {
    var frames = extractMfccFrames(signal, params);
    var n = frames.length;
    var dim = params.n_mfcc;
    var mid = Math.max(1, Math.floor(n / 2));
    var feat = new Float64Array(dim * 6);
    for (var d = 0; d < dim; d++) {
      var mean = 0, head = 0, tail = 0;
      for (var i = 0; i < n; i++) {
        mean += frames[i][d];
        if (i < mid) head += frames[i][d];
        else tail += frames[i][d];
      }
      mean /= n;
      head /= mid;
      tail /= (n - mid);
      var varSum = 0;
      for (var j = 0; j < n; j++) {
        var diff = frames[j][d] - mean;
        varSum += diff * diff;
      }
      feat[d] = mean;
      feat[dim + d] = Math.sqrt(varSum / n);
      feat[dim * 2 + d] = head;
      feat[dim * 3 + d] = tail;
    }
    var deltas = deltaMfcc(frames, 2);
    for (var dd = 0; dd < dim; dd++) {
      var dm = 0;
      for (var ii = 0; ii < n; ii++) dm += deltas[ii][dd];
      dm /= n;
      var dv = 0;
      for (var jj = 0; jj < n; jj++) {
        var df = deltas[jj][dd] - dm;
        dv += df * df;
      }
      feat[dim * 4 + dd] = dm;
      feat[dim * 5 + dd] = Math.sqrt(dv / n);
    }
    return feat;
  }

  /** MLP 前向，返回逐层激活（含 Softmax 输出）；自动识别两级级联模型 */
  function forwardActivations(feature, model) {
    if (model && model.stages && model.stages.length === 2) {
      var gate = model.stages[0];
      var voice = model.stages[1];
      var gateOut = forwardActivations(feature, gate).slice(-1)[0].values;
      var pMusic = gateOut[1];
      var mainActs = forwardActivations(feature, voice);
      var p7 = mainActs[mainActs.length - 1].values;
      var combined = [];
      for (var c = 0; c < p7.length; c++) combined.push(p7[c] * (1 - pMusic));
      combined.push(pMusic);
      mainActs[mainActs.length - 1] = { name: "输出层 · Softmax（8 类 · 含音乐门控）", values: combined };
      mainActs.musicGate = pMusic;
      return mainActs;
    }
    var a = Array.from(feature);
    var layers = model.weights;
    var acts = [{ name: "输入层 · " + a.length + " 维 MFCC 特征", values: a }];
    for (var i = 0; i < layers.length; i++) {
      var W = layers[i].W, b = layers[i].b;
      var outDim = W[0].length;
      var z = new Float64Array(outDim);
      for (var o = 0; o < outDim; o++) {
        var s = b[o];
        for (var j = 0; j < a.length; j++) s += a[j] * W[j][o];
        z[o] = s;
      }
      if (i === layers.length - 1) {
        var mx = -Infinity;
        for (var q = 0; q < outDim; q++) if (z[q] > mx) mx = z[q];
        var ex = new Float64Array(outDim), sum = 0;
        for (var r = 0; r < outDim; r++) { ex[r] = Math.exp(z[r] - mx); sum += ex[r]; }
        a = Array.from(ex).map(function (v) { return v / sum; });
        acts.push({ name: "输出层 · Softmax（" + outDim + " 类）", values: a });
      } else {
        a = Array.from(z).map(function (v) { return v > 0 ? v : 0; });
        acts.push({ name: "隐藏层 " + (i + 1) + " · ReLU（" + outDim + " 神经元）", values: a });
      }
    }
    return acts;
  }

  function predictProba(feature, model) {
    return forwardActivations(feature, model).slice(-1)[0].values;
  }

  /** 单段 16kHz 信号推理 */
  function predictSegment(signal16k, model) {
    var feat = extractFeature(signal16k, model.params);
    var acts = forwardActivations(feat, model);
    var probs = acts[acts.length - 1].values;
    var best = 0;
    for (var i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
    return {
      command: model.classes[best],
      index: best,
      confidence: probs[best],
      probs: probs,
      feature: Array.from(feat),
      activations: acts,
      mfccFrames: extractMfccFrames(signal16k, model.params),
      usedSegment: signal16k,
    };
  }

  /** 任意采样率：先裁静音，超长则滑动窗口取置信度最高的一段 */
  function predict(signal, srcSr, model) {
    var x = resample(signal, srcSr, model.params.sr);
    x = trimSilence(x, model.params.sr, 40);
    if (x.length < model.params.n_fft) {
      var padded = new Float64Array(model.params.n_fft);
      padded.set(x);
      x = padded;
    }
    var maxWin = Math.round(2.2 * model.params.sr);
    if (x.length <= maxWin) return predictSegment(x, model);

    var win = Math.round(1.2 * model.params.sr);
    var step = Math.round(0.3 * model.params.sr);
    var best = null;
    for (var off = 0; off + win <= x.length; off += step) {
      var r = predictSegment(x.subarray(off, off + win), model);
      if (!best || r.confidence > best.confidence) best = r;
    }
    var tail = x.subarray(Math.max(0, x.length - win));
    var rTail = predictSegment(tail, model);
    if (!best || rTail.confidence > best.confidence) best = rTail;
    best.windowed = true;
    return best;
  }

  var Engine = {
    hzToMel: hzToMel,
    melToHz: melToHz,
    resample: resample,
    trimSilence: trimSilence,
    deltaMfcc: deltaMfcc,
    extractMfccFrames: extractMfccFrames,
    extractFeature: extractFeature,
    forwardActivations: forwardActivations,
    predictProba: predictProba,
    predict: predict,
    predictSegment: predictSegment,
  };

  if (typeof module !== "undefined" && module.exports) module.exports = Engine;
  else root.CommandEngine = Engine;
})(typeof window !== "undefined" ? window : globalThis);
