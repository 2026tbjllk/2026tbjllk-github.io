/*
 * 元音识别浏览器端推理引擎
 * ========================
 * 纯 JavaScript 复现 vowel/mfcc.py 与 mlp_multiclass.py：
 *   预加重 -> 分帧加汉明窗 -> FFT功率谱 -> Mel滤波器组 -> log -> DCT-II(ortho)
 *   -> 时间均值+标准差(26维) -> MLP(26-48-24-5, ReLU/Softmax)
 * 无后端、无外部依赖，直接读取 assets/model.json 即可推理。
 */
(function (root) {
  "use strict";

  var PI = Math.PI;

  function hzToMel(hz) { return 2595 * Math.log10(1 + hz / 700); }
  function melToHz(mel) { return 700 * (Math.pow(10, mel / 2595) - 1); }

  /** 线性插值重采样到目标采样率 */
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

  /** 生成并缓存 MFCC 计算所需的所有查找表 */
  function buildTables(p) {
    var nFft = p.n_fft;
    var nBins = nFft / 2 + 1;
    var frameLen = nFft;
    var nFilters = p.n_filters;
    var nMfcc = p.n_mfcc;

    // 汉明窗：与 scipy.signal.get_window("hamming", N) 完全一致（2πn/N）
    var hamming = new Float64Array(frameLen);
    for (var n = 0; n < frameLen; n++) {
      hamming[n] = 0.54 - 0.46 * Math.cos(2 * PI * n / frameLen);
    }

    // DFT 基表（400 点非 2 的幂，直接 DFT 并预计算正余弦，单条音频 < 50ms）
    var cosT = new Float64Array(nBins * frameLen);
    var sinT = new Float64Array(nBins * frameLen);
    for (var k = 0; k < nBins; k++) {
      for (var t = 0; t < frameLen; t++) {
        var ang = -2 * PI * k * t / nFft;
        cosT[k * frameLen + t] = Math.cos(ang);
        sinT[k * frameLen + t] = Math.sin(ang);
      }
    }

    // Mel 三角滤波器组（与 mfcc.py:mel_filterbank 完全一致）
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
      // 避免全零行：检查该行是否有非零值
      var sumRow = 0;
      for (var s = 0; s < nBins; s++) sumRow += fb[row + s];
      if (sumRow === 0 && center < nBins) fb[row + center] = 1.0;
    }

    // DCT-II (ortho) 基表：scipy.fft.dct(x, type=2, norm="ortho")[:, :n_mfcc]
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

  /** 提取逐帧 MFCC：(n_frames, n_mfcc) 的二维数组 */
  function extractMfccFrames(signal, params) {
    var p = params;
    var nFft = p.n_fft;
    var frameStep = p.frame_step;
    var nBins = nFft / 2 + 1;
    var T = tableCache[p.sr] || (tableCache[p.sr] = buildTables(p));

    // 1. 预加重
    var emph = new Float64Array(signal.length);
    if (signal.length > 0) {
      emph[0] = signal[0];
      for (var i = 1; i < signal.length; i++) {
        emph[i] = signal[i] - p.pre_emphasis * signal[i - 1];
      }
    }

    // 2. 分帧（不足一帧则补零）
    var padded = emph;
    if (emph.length < nFft) {
      padded = new Float64Array(nFft);
      padded.set(emph);
    }
    var nFrames = 1 + Math.floor((padded.length - nFft) / frameStep);
    var mfcc = [];

    for (var fr = 0; fr < nFrames; fr++) {
      var off = fr * frameStep;
      // 3. 加窗
      var win = new Float64Array(nFft);
      for (var n = 0; n < nFft; n++) win[n] = padded[off + n] * T.hamming[n];

      // 4. 功率谱（实数 DFT，只算 0..nFft/2）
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

      // 5. Mel 滤波器组 + log
      var melE = new Float64Array(p.n_filters);
      for (var m = 0; m < p.n_filters; m++) {
        var acc = 0, row = m * nBins;
        for (var b = 0; b < nBins; b++) acc += power[b] * T.fb[row + b];
        melE[m] = Math.log(Math.max(acc, 1e-10));
      }

      // 6. DCT-II ortho，取前 n_mfcc 维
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

  /** 提取 26 维分类特征（13 维均值 + 13 维标准差） */
  function extractFeature(signal, params) {
    var frames = extractMfccFrames(signal, params);
    var n = frames.length;
    var dim = params.n_mfcc;
    var feat = new Float64Array(dim * 2);
    for (var d = 0; d < dim; d++) {
      var mean = 0;
      for (var i = 0; i < n; i++) mean += frames[i][d];
      mean /= n;
      var varSum = 0;
      for (var j = 0; j < n; j++) {
        var diff = frames[j][d] - mean;
        varSum += diff * diff;
      }
      feat[d] = mean;
      feat[dim + d] = Math.sqrt(varSum / n);
    }
    return feat;
  }

  /** MLP 前向传播，返回五类概率 */
  function predictProba(feature, model) {
    var a = Array.from(feature);
    var layers = model.weights;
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
        // Softmax（数值稳定）
        var mx = -Infinity;
        for (var q = 0; q < outDim; q++) if (z[q] > mx) mx = z[q];
        var ex = new Float64Array(outDim), sum = 0;
        for (var r = 0; r < outDim; r++) { ex[r] = Math.exp(z[r] - mx); sum += ex[r]; }
        return Array.from(ex).map(function (v) { return v / sum; });
      }
      // ReLU
      a = Array.from(z).map(function (v) { return v > 0 ? v : 0; });
    }
    return a;
  }

  /** 从 16kHz 原始采样直接识别 */
  function predictFromSamples(signal16k, model) {
    var feat = extractFeature(signal16k, model.params);
    var probs = predictProba(feat, model);
    var best = 0;
    for (var i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
    return {
      vowel: model.classes[best],
      index: best,
      confidence: probs[best],
      probs: probs,
      feature: Array.from(feat),
    };
  }

  /** 从任意采样率的音频识别（自动重采样到 16kHz） */
  function predict(signal, srcSr, model) {
    return predictFromSamples(resample(signal, srcSr, model.params.sr), model);
  }

  var Engine = {
    hzToMel: hzToMel,
    melToHz: melToHz,
    resample: resample,
    extractMfccFrames: extractMfccFrames,
    extractFeature: extractFeature,
    predictProba: predictProba,
    predict: predict,
    predictFromSamples: predictFromSamples,
  };

  if (typeof module !== "undefined" && module.exports) module.exports = Engine;
  else root.VowelEngine = Engine;
})(typeof window !== "undefined" ? window : globalThis);
