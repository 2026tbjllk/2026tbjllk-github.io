"""
MFCC (Mel-Frequency Cepstral Coefficients) 特征提取 —— 纯 NumPy/SciPy 实现
==========================================================================
语音识别的标准前端特征，流程：
  预加重 → 分帧加窗(25ms/10ms) → FFT → 功率谱 → Mel 滤波器组 → log → DCT → MFCC
不依赖 librosa，每一步都可读，便于教学理解。

对外提供两个函数：
  extract_mfcc_frames(signal) -> (n_frames, 13) 逐帧 MFCC，用于频谱热力图可视化
  extract_feature(signal)     -> 固定长度向量(26维)，用于 MLP 分类
"""
import numpy as np
from scipy.fft import rfft, dct
from scipy.signal import get_window

SR = 16000
N_MFCC = 13
N_FILTERS = 26
FRAME_MS = 25
STRIDE_MS = 10


def pre_emphasis(signal, alpha=0.97):
    """预加重：提升高频分量，平衡整体频谱。"""
    return np.append(signal[0], signal[1:] - alpha * signal[:-1])


def framing(signal, sr=SR, frame_ms=FRAME_MS, stride_ms=STRIDE_MS):
    """分帧：25ms 汉明窗，10ms 帧移。"""
    frame_len = int(round(sr * frame_ms / 1000))
    frame_step = int(round(sr * stride_ms / 1000))
    if len(signal) < frame_len:
        signal = np.pad(signal, (0, frame_len - len(signal)))
    n_frames = 1 + (len(signal) - frame_len) // frame_step
    frames = np.lib.stride_tricks.sliding_window_view(signal, frame_len)[::frame_step][:n_frames]
    return frames


def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700.0)


def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595.0) - 1)


def mel_filterbank(n_fft, sr=SR, n_filters=N_FILTERS):
    """构造 Mel 三角滤波器组，形状 (n_filters, n_fft//2+1)。"""
    n_bins = n_fft // 2 + 1
    mel_pts = np.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_filters + 2)
    hz_pts = mel_to_hz(mel_pts)
    bins = np.floor(n_fft * hz_pts / sr).astype(int)

    fb = np.zeros((n_filters, n_bins))
    for m in range(1, n_filters + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            for k in range(left, min(center, n_bins)):
                fb[m - 1, k] = (k - left) / (center - left)
        if right > center:
            for k in range(center, min(right, n_bins)):
                fb[m - 1, k] = (right - k) / (right - center)
        # 避免全零行
        if fb[m - 1].sum() == 0 and center < n_bins:
            fb[m - 1, center] = 1.0
    return fb


def extract_mfcc_frames(signal, sr=SR, n_mfcc=N_MFCC, with_delta=False):
    """返回逐帧 MFCC：(n_frames, n_mfcc) [+ delta]。"""
    emph = pre_emphasis(signal)
    frames = framing(emph, sr)
    frames = frames * get_window("hamming", frames.shape[1])

    n_fft = frames.shape[1]
    power = np.abs(rfft(frames, n=n_fft, axis=1)) ** 2
    fb = mel_filterbank(n_fft, sr)
    mel_energy = np.log(np.maximum(power @ fb.T, 1e-10))
    mfcc = dct(mel_energy, type=2, axis=1, norm="ortho")[:, :n_mfcc]

    if with_delta:
        delta = np.zeros_like(mfcc)
        delta[1:-1] = (mfcc[2:] - mfcc[:-2]) / 2.0
        delta[0] = mfcc[1] - mfcc[0]
        delta[-1] = mfcc[-1] - mfcc[-2]
        mfcc = np.column_stack([mfcc, delta])
    return mfcc


def extract_feature(signal, sr=SR, n_mfcc=N_MFCC):
    """
    把变长音频压成固定长度向量，供 MLP 分类：
    对每个 MFCC 维度取时间均值和标准差 → 2*n_mfcc 维。
    """
    mfcc = extract_mfcc_frames(signal, sr, n_mfcc)
    mean = mfcc.mean(axis=0)
    std = mfcc.std(axis=0)
    feat = np.concatenate([mean, std])
    # 标准化（用每维的全局量级，避免量纲差异）
    return feat


if __name__ == "__main__":
    from vowel_synth import synthesize_vowel
    y = synthesize_vowel("a", seed=0)
    frames = extract_mfcc_frames(y)
    feat = extract_feature(y)
    print("MFCC frames:", frames.shape, "feature vec:", feat.shape)
    print("feature sample:", np.round(feat[:6], 2))
