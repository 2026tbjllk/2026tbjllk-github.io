"""
共振峰元音合成器 (Formant Synthesis)
====================================
语音学原理：元音由声带振动产生基频谐波，再经声道共振塑形。
不同元音的区分主要靠前三个共振峰频率 (F1, F2, F3)。

这里用级联共振峰滤波器合成 /a e i o u/ 五个元音，
并加入随机基频(模拟不同说话人)、时长、轻声带噪声等变化做数据增强。
完全离线、可复现，不依赖任何 TTS 或外部音频库。
"""
import numpy as np
import wave
import os
from scipy.signal import lfilter

SR = 16000  # 采样率 16kHz（语音识别标准）

# 元音共振峰频率 (F1,F2,F3)，单位 Hz —— 取自经典语音学测量值（男声平均）
# /i/ 前高元音 F1低 F2高；/u/ 后高元音 F1低 F2低；/a/ 低元音 F1高
VOWELS = {
    "a": (730, 1090, 2440),
    "e": (530, 1840, 2480),
    "i": (270, 2290, 3010),
    "o": (570,  840, 2410),
    "u": (300,  870, 2240),
}
VOWEL_LIST = list(VOWELS.keys())


def _glottal_source(duration, f0, rng, jitter=0.02, shimmer=0.05):
    """声带振动源：带 jitter(频率微扰) 和 shimmer(幅度微扰) 的谐波脉冲串。"""
    n = int(SR * duration)
    t = np.arange(n) / SR
    # 基频随时间轻微漂移，更自然
    f0_t = f0 * (1 + jitter * np.sin(2 * np.pi * 3.7 * t) + rng.normal(0, jitter * 0.3, n) * 0.0)
    phase = np.cumsum(2 * np.pi * f0_t / SR)
    # 用多个谐波叠加近似声门波（比纯正弦更接近真实声带）
    source = np.zeros(n)
    for k in range(1, 9):
        source += (1.0 / k) * np.sin(k * phase)
    # shimmer：逐周期幅度微扰
    env = 1 + shimmer * np.sin(2 * np.pi * rng.uniform(4, 9) * t)
    source *= env
    return source / (np.max(np.abs(source)) + 1e-9)


def _formant_filter(signal, freq, bw, gain=1.0):
    """二阶带通谐振器，实现单个共振峰（lfilter 矢量化）。"""
    w0 = 2 * np.pi * freq / SR
    alpha = np.sin(w0) / (2 * (freq / bw))  # Q = freq / bw
    b = np.array([alpha, 0.0, -alpha]) / (1 + alpha)
    a = np.array([1 + alpha, -2 * np.cos(w0), 1 - alpha]) / (1 + alpha)
    return lfilter(b, a, signal) * gain


def synthesize_vowel(vowel, duration=0.45, f0=120.0, noise_level=0.01, seed=0):
    """合成单个元音音频。"""
    rng = np.random.default_rng(seed)
    f1, f2, f3 = VOWELS[vowel]
    # 共振峰带宽
    bws = [(60, 90, 120), (80, 110, 140), (70, 100, 130)]
    # 加入说话人差异：共振峰整体缩放 ±8%
    scale = rng.uniform(0.93, 1.07)
    f1, f2, f3 = f1 * scale, f2 * scale, f3 * scale

    src = _glottal_source(duration, f0, rng)
    # 级联三个共振峰滤波器
    y = (_formant_filter(src, f1, 80, 1.0)
         + _formant_filter(src, f2, 110, 0.6)
         + _formant_filter(src, f3, 140, 0.3))
    y += _formant_filter(src, 2800, 200, 0.15)  # 高频棱角

    # 轻声带摩擦噪声
    y += rng.normal(0, noise_level, len(y))

    # 起音/收音包络（避免爆音）
    n = len(y)
    attack = int(0.03 * SR)
    release = int(0.08 * SR)
    env = np.ones(n)
    env[:attack] = np.linspace(0, 1, attack)
    env[-release:] = np.linspace(1, 0, release)
    y *= env

    return y / (np.max(np.abs(y)) + 1e-9) * 0.8


def save_wav(path, y, sr=SR):
    """保存为 16-bit PCM WAV。"""
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def generate_dataset(n_per_vowel=60, out_dir=None, seed=0):
    """生成完整数据集：每个元音 n_per_vowel 条，不同基频模拟不同说话人。"""
    rng = np.random.default_rng(seed)
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(__file__), "assets", "audio")
    os.makedirs(out_dir, exist_ok=True)
    records = []
    idx = 0
    for v in VOWEL_LIST:
        for _ in range(n_per_vowel):
            # 男女声基频范围：男 85-155Hz，女 165-255Hz
            if rng.random() < 0.5:
                f0 = rng.uniform(85, 155)
            else:
                f0 = rng.uniform(165, 255)
            dur = rng.uniform(0.35, 0.60)
            noise = rng.uniform(0.005, 0.03)
            y = synthesize_vowel(v, duration=dur, f0=f0, noise_level=noise, seed=seed + idx)
            fname = f"{v}_{idx:04d}.wav"
            save_wav(os.path.join(out_dir, fname), y)
            records.append({"file": fname, "vowel": v, "label": VOWEL_LIST.index(v),
                            "f0": round(f0, 1), "duration": round(dur, 3)})
            idx += 1
    return records


if __name__ == "__main__":
    recs = generate_dataset(n_per_vowel=60, seed=0)
    print(f"generated {len(recs)} wav files")
    for v in VOWEL_LIST:
        print(v, sum(1 for r in recs if r["vowel"] == v))
