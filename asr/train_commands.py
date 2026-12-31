"""
中文指令词 MLP 识别 —— 数据生成、增强、训练与权重导出
=====================================================
5 个指令词：你好 / 开始 / 停止 / 播放 / 暂停
- 用 edge-tts（微软在线中文语音）生成多个音色、多个语速的基础音频
- 对基础音频做变速、变响度、加噪、静音裁剪等增强，提升对真实人声的泛化
- 按现有 MFCC 前端（预加重→分帧→汉明窗→DFT→Mel→log→DCT-II→均值+标准差 26 维）
- 训练 MLP（26 -> 64 -> 32 -> 5，ReLU/Softmax），导出 assets/model.json

运行：python train_commands.py
输出：assets/model.json、assets/audio/cmd_*.wav（5 个试听样例）
"""
import asyncio
import json
import os
import sys
import wave
import numpy as np

import av
import edge_tts

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "..", "vowel"))
from mfcc import extract_feature, extract_mfcc_frames, mel_filterbank, SR, N_MFCC, N_FILTERS, FRAME_MS, STRIDE_MS


def extract_command_feature(signal):
    """
    52 维指令词特征：13 维全局 MFCC 均值 + 13 维全局标准差
    + 13 维前半段均值 + 13 维后半段均值。
    后半组保留了音节先后顺序（如「开始」是 开→始，「你好」是 你→好），
    对跨说话人泛化很关键。
    """
    frames = extract_mfcc_frames(signal)
    n = len(frames)
    mid = max(1, n // 2)
    mean = frames.mean(axis=0)
    std = frames.std(axis=0)
    head = frames[:mid].mean(axis=0)
    tail = frames[mid:].mean(axis=0)
    return np.concatenate([mean, std, head, tail])
from mlp_multiclass import MLPClassifier

ASSETS = os.path.join(BASE, "assets")
AUDIO = os.path.join(ASSETS, "audio")
TMP = os.path.join(BASE, "_tts")
os.makedirs(AUDIO, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

COMMANDS = ["你好", "开始", "停止", "播放", "暂停"]
VOICES = [
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-YunyangNeural",
    "zh-CN-liaoning-XiaobeiNeural",
]
TEST_VOICE = VOICES[-1]  # 留一个未见过的音色做泛化测试


async def synth_all():
    """生成 5 词 × 6 音色 = 30 条基础 mp3（并发，限制并发数避免限流）。"""
    sem = asyncio.Semaphore(5)
    jobs = []
    for ci, word in enumerate(COMMANDS):
        for vi, voice in enumerate(VOICES):
            jobs.append((ci, vi, word, voice))

    async def one(ci, vi, word, voice):
        path = os.path.join(TMP, f"c{ci}_v{vi}.mp3")
        async with sem:
            if not os.path.exists(path) or os.path.getsize(path) < 1000:
                for attempt in range(3):
                    try:
                        await edge_tts.Communicate(word, voice).save(path)
                        break
                    except Exception as e:
                        if attempt == 2:
                            raise
                        await asyncio.sleep(1.5)
        return path

    paths = await asyncio.gather(*[one(*j) for j in jobs])
    print(f"[1/4] 合成完成：{len(paths)} 条基础音频")
    return paths


def decode_mp3_16k(path):
    """用 PyAV 把 mp3 解码为 16kHz 单声道 float64。"""
    out = []
    with av.open(path) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        for frame in container.decode(stream):
            for rf in resampler.resample(frame):
                out.append(rf.to_ndarray().reshape(-1))
        for rf in resampler.resample(None):
            out.append(rf.to_ndarray().reshape(-1))
    if not out:
        raise RuntimeError("空音频: " + path)
    return np.concatenate(out).astype(np.float64)


def trim_silence(x, pad_ms=40):
    """裁掉首尾静音，再补少量静音，对齐不同语速的起点。"""
    peak = np.max(np.abs(x))
    if peak < 1e-8:
        return x
    thr = max(0.008, peak * 0.03)
    idx = np.flatnonzero(np.abs(x) > thr)
    if len(idx) == 0:
        return x
    lo, hi = idx[0], idx[-1] + 1
    pad = int(SR * pad_ms / 1000)
    lo = max(0, lo - pad)
    hi = min(len(x), hi + pad)
    return x[lo:hi]


def save_wav(path, x):
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())


def speed_perturb(x, factor):
    """线性插值变速（factor<1 变慢，>1 变快）。"""
    n = max(1, int(round(len(x) / factor)))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)


def augment(x, rng, idx):
    """生成一条增强样本：变速 + 音量缩放 + 轻噪声 + 起点微移。"""
    speeds = [0.86, 0.93, 1.0, 1.08, 1.16, 1.24]
    factor = speeds[idx % len(speeds)] * rng.uniform(0.97, 1.03)
    y = speed_perturb(x, factor)
    gain = rng.uniform(0.75, 1.25)
    y = y * gain
    rms = np.sqrt(np.mean(y * y)) + 1e-9
    snr = rng.uniform(24, 38)
    noise = rng.normal(0, rms / (10 ** (snr / 20)), size=len(y))
    y = y + noise
    # 起点随机裁 0~30ms 的静音，模拟按键时机差异
    cut = min(int(rng.uniform(0, 0.03 * SR)), max(0, len(y) - int(0.25 * SR)))
    return y[cut:]


def main():
    asyncio.run(synth_all())

    print("[2/4] 解码与增强 ...")
    Xtr, ytr, Xte, yte = [], [], [], []
    demos = {}
    base_by_cmd = {}
    rng = np.random.default_rng(42)

    for ci, word in enumerate(COMMANDS):
        base_by_cmd[ci] = []
        for vi, voice in enumerate(VOICES):
            raw = decode_mp3_16k(os.path.join(TMP, f"c{ci}_v{vi}.mp3"))
            clean = trim_silence(raw)
            base_by_cmd[ci].append((vi, clean))
            if vi == 0:
                fname = f"cmd_{ci}.wav"
                save_wav(os.path.join(AUDIO, fname), clean)
                demos[word] = fname

        for vi, clean in base_by_cmd[ci]:
            is_test = (VOICES[vi] == TEST_VOICE)
            # 每条基础音频生成 8 个增强变体（含原始）
            variants = [clean]
            for k in range(7):
                variants.append(augment(clean, rng, k + vi))
            for v in variants:
                feat = extract_command_feature(v)
                if is_test:
                    Xte.append(feat); yte.append(ci)
                else:
                    Xtr.append(feat); ytr.append(ci)

    Xtr, ytr = np.array(Xtr), np.array(ytr)
    Xte, yte = np.array(Xte), np.array(yte)
    print(f"  训练 {len(Xtr)} 条，测试 {len(Xte)} 条（测试用未见过的音色 {TEST_VOICE}）")

    print("[3/4] 训练 MLP（52 -> 64 -> 32 -> 5）...")
    model = MLPClassifier([52, 64, 32], n_classes=5, activation="relu", seed=0)
    model.fit(Xtr, ytr, epochs=400, lr=0.003, optimizer="adam", X_val=Xte, y_val=yte)
    train_acc = float(model.accuracy(Xtr, ytr))
    test_acc = float(model.accuracy(Xte, yte))
    print(f"  train acc={train_acc:.4f}  held-out-speaker test acc={test_acc:.4f}")

    demo_probs = {}
    for ci, word in enumerate(COMMANDS):
        clean = base_by_cmd[ci][0][1]
        p = model.predict_proba(extract_command_feature(clean).reshape(1, -1))[0]
        demo_probs[word] = [round(float(x), 5) for x in p]
        pred = COMMANDS[int(np.argmax(p))]
        print(f"  demo /{word}/ -> /{pred}/ ({max(p):.4f})")

    print("[4/4] 导出 assets/model.json ...")
    n_fft = int(round(SR * FRAME_MS / 1000))
    payload = {
        "version": 2,
        "task": "chinese-command-mlp",
        "classes": COMMANDS,
        "demos": demos,
        "params": {
            "sr": SR,
            "n_mfcc": N_MFCC,
            "n_filters": N_FILTERS,
            "frame_ms": FRAME_MS,
            "stride_ms": STRIDE_MS,
            "pre_emphasis": 0.97,
            "n_fft": n_fft,
            "frame_step": int(round(SR * STRIDE_MS / 1000)),
            "feature_dim": 52,
            "feature_mode": "halves",
        },
        "arch": [52, 64, 32, 5],
        "activation": "relu",
        "weights": [
            {"W": w.tolist(), "b": b.ravel().tolist()}
            for w, b in zip(model.W, model.b)
        ],
        "metrics": {
            "train_acc": round(train_acc, 4),
            "test_acc": round(test_acc, 4),
            "n_voices": len(VOICES),
            "n_train": len(Xtr),
            "n_test": len(Xte),
        },
        "demo_probs": demo_probs,
    }
    out = os.path.join(ASSETS, "model.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"DONE -> {out} ({os.path.getsize(out)} bytes)")

    # 导出临时校验数据（供 Node 对拍 JS 引擎）
    sig = base_by_cmd[0][0][1]
    verify = {
        "signal": [round(float(x), 8) for x in sig],
        "mel_filterbank": [[round(float(x), 8) for x in row] for row in mel_filterbank(n_fft, SR)],
        "mfcc_frames": [[round(float(x), 8) for x in row] for row in extract_mfcc_frames(sig)],
        "feature": [round(float(x), 8) for x in extract_command_feature(sig)],
        "probs": [round(float(x), 8) for x in model.predict_proba(extract_command_feature(sig).reshape(1, -1))[0]],
    }
    with open(os.path.join(BASE, "_verify_data.json"), "w", encoding="utf-8") as f:
        json.dump(verify, f)


if __name__ == "__main__":
    main()
