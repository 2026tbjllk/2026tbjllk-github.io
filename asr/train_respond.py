"""
声音识别与回应 MLP —— 8 类数据生成、增强、训练与权重导出
========================================================
类别：你好 / 开始 / 停止 / 播放 / 暂停 / 笑声 / 哭声 / 音乐
- 5 个中文指令词：edge-tts 6 种音色合成 + 变速/加噪增强（沿用 train_commands.py）
- 笑声 / 哭声：ESC-50 真实录音（laughing 40、crying_baby 40），按 fold 5 留出
- 音乐：GTZAN 真实乐曲片段（蓝调/古典/乡村/迪斯科/嘻哈/爵士/金属/流行/雷鬼/摇滚）
  + Wikimedia Commons 公共领域曲目，按文件级留出，检验「没听过的歌」
- 特征：78 维（13 维 MFCC 的全局均值/标准差/前半均值/后半均值 = 52，
  再加一阶差分 delta MFCC 的均值/标准差 = 26）
- 模型：两级级联 MLP
  · 第一级「音乐门控」：78 -> 8 -> 2（含特征抖动抗扰动增强），判断音乐 / 非音乐
  · 第二级「声音分类」：78 -> 64 -> 32 -> 7，细分 5 个指令词 + 笑声 + 哭声
  · 最终概率 = 第二级概率 × (1 - 音乐概率)，音乐类概率 = 音乐门控概率
- 输出：assets/model.json、assets/audio/cmd_0..7.wav

数据来源：ESC-50 (CC BY-NC)、GTZAN (Music Genre Classification Dataset)、
Wikimedia Commons (公共领域)。运行前先执行 python fetch_data.py。
"""
import asyncio
import csv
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
from mlp_multiclass import MLPClassifier

ASSETS = os.path.join(BASE, "assets")
AUDIO = os.path.join(ASSETS, "audio")
TMP = os.path.join(BASE, "_tts")
ESC_DIR = os.path.join(BASE, "_esc50")
ESC_AUDIO = os.path.join(ESC_DIR, "audio")
MUSIC_DIR = os.path.join(BASE, "_music")
os.makedirs(AUDIO, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

COMMANDS = ["你好", "开始", "停止", "播放", "暂停"]
CLASSES = COMMANDS + ["笑声", "哭声", "音乐"]
VOICES = [
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-YunyangNeural",
    "zh-CN-liaoning-XiaobeiNeural",
]
TEST_VOICE = VOICES[-1]
TEST_FOLD = 5

JOKES = [
    "为什么数学书总是很忧郁？——因为它有太多的问题。",
    "小白兔去面包店问：有一百个小面包吗？老板说没有。第二天还是没有。第三天老板熬夜烤了一百个，小白兔说：太好了，给我来两个。",
    "我给路由器起名叫 Difficulty，现在每次断网，系统就提示：Difficulty 已断开连接。",
    "医生说我维生素 D 不够，难怪我白天总想睡，晚上却精神得像夜行动物。",
    "一块三分熟的牛排在街上走，看见一块五分熟的牛排却没打招呼，为什么？——因为他们不熟。",
    "什么动物最容易摔倒？——狐狸，因为它很狡猾（脚滑）。",
    "朋友说他最擅长的乐器是退堂鼓，打得特别响。",
    "从前有个人叫小蔡，后来被端走了。",
    "为什么程序员分不清万圣节和圣诞节？——因为 Oct 31 等于 Dec 25。",
    "一只蜗牛被两只乌龟抢劫，警察问案发时在哪，蜗牛说：我不知道，一切都发生得太快了。",
]
COMFORTS = [
    "别难过啦，我在呢。慢慢呼吸，把不开心都交给这一小段声音，它会过去的。",
    "哭出来也没关系的，温柔一点对待自己。等情绪缓一缓，我陪你重新开始。",
    "听见你有点委屈了……不用急着坚强，先让自己歇一歇，我一直都在这里。",
    "这一刻允许自己软一下就好。天不会一直下雨，等我陪你等云散开，好吗？",
    "没关系的，谁都会有想哭的时候。把肩膀放松一点，深呼吸，我们慢慢来。",
]


def delta_mfcc(frames, K=2):
    n, d = frames.shape
    out = np.zeros_like(frames)
    den = 2 * sum(k * k for k in range(1, K + 1))
    for t in range(n):
        acc = np.zeros(d)
        for k in range(1, K + 1):
            acc += k * (frames[min(n - 1, t + k)] - frames[max(0, t - k)])
        out[t] = acc / den
    return out


def extract_command_feature(signal):
    frames = extract_mfcc_frames(signal)
    n = len(frames)
    mid = max(1, n // 2)
    mean = frames.mean(axis=0)
    std = frames.std(axis=0)
    head = frames[:mid].mean(axis=0)
    tail = frames[mid:].mean(axis=0)
    d = delta_mfcc(frames)
    return np.concatenate([mean, std, head, tail, d.mean(axis=0), d.std(axis=0)])


def decode_any_16k(path):
    """用 PyAV 解码 mp3 / wav / ogg / flac 等任意格式到单声道 16kHz float64。"""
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
    n = max(1, int(round(len(x) / factor)))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)


def augment(x, rng, idx):
    speeds = [0.86, 0.93, 1.0, 1.08, 1.16, 1.24]
    factor = speeds[idx % len(speeds)] * rng.uniform(0.97, 1.03)
    y = speed_perturb(x, factor)
    gain = rng.uniform(0.75, 1.25)
    y = y * gain
    rms = np.sqrt(np.mean(y * y)) + 1e-9
    snr = rng.uniform(24, 38)
    noise = rng.normal(0, rms / (10 ** (snr / 20)), size=len(y))
    y = y + noise
    cut = min(int(rng.uniform(0, 0.03 * SR)), max(0, len(y) - int(0.25 * SR)))
    return y[cut:]


async def synth_all():
    sem = asyncio.Semaphore(5)
    jobs = [(ci, vi, word, voice)
            for ci, word in enumerate(COMMANDS)
            for vi, voice in enumerate(VOICES)]

    async def one(ci, vi, word, voice):
        path = os.path.join(TMP, f"c{ci}_v{vi}.mp3")
        async with sem:
            if not os.path.exists(path) or os.path.getsize(path) < 1000:
                for attempt in range(3):
                    try:
                        await edge_tts.Communicate(word, voice).save(path)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        await asyncio.sleep(1.5)
        return path

    await asyncio.gather(*[one(*j) for j in jobs])
    print("[1/5] 中文指令词合成完成：", len(jobs), "条")


def pick_window(x, rng, win_sec=1.2, random_offset=True):
    win = int(round(win_sec * SR))
    if len(x) <= win:
        padded = np.zeros(win)
        padded[:len(x)] = x
        return padded
    step = int(0.1 * SR)
    energies = []
    for off in range(0, len(x) - win + 1, step):
        seg = x[off:off + win]
        energies.append((float(np.mean(seg * seg)), off))
    energies.sort(reverse=True)
    top = energies[:max(1, min(5, len(energies)))]
    off = top[int(rng.integers(0, len(top)))][1] if random_offset else top[0][1]
    return x[off:off + win]


def balance_classes(X, y, target, rng):
    """把每类训练样本数拉齐到 target：多则随机抽样，少则加轻微特征抖动。"""
    Xb, yb = [], []
    for ci in range(len(CLASSES)):
        idx = np.flatnonzero(y == ci)
        if len(idx) == 0:
            continue
        if len(idx) >= target:
            idx = rng.choice(idx, target, replace=False)
            Xb.extend(X[idx])
            yb.extend([ci] * target)
        else:
            base = X[idx]
            Xb.extend(base)
            need = target - len(idx)
            scale = base.std(axis=0) * 0.06 + 1e-5
            picks = rng.integers(0, len(base), size=need)
            Xb.extend(base[picks] + rng.normal(0, 1, size=(need, base.shape[1])) * scale)
            yb.extend([ci] * target)
    return np.array(Xb), np.array(yb)


def collect_music_files():
    files = []
    for folder in [os.path.join(MUSIC_DIR, "gtzan"), MUSIC_DIR]:
        if not os.path.isdir(folder):
            continue
        for fn in sorted(os.listdir(folder)):
            p = os.path.join(folder, fn)
            if not os.path.isfile(p) or fn.endswith(".tar.gz"):
                continue
            if fn.lower().endswith((".wav", ".mp3", ".ogg", ".oga", ".flac")) and os.path.getsize(p) > 50000:
                if p not in files:
                    files.append(p)
    return files


def main():
    asyncio.run(synth_all())
    rng = np.random.default_rng(2026)
    Xtr, ytr, Xte, yte = [], [], [], []
    demos = {}
    ci_music = len(COMMANDS) + 2

    # ---- A. 5 个中文指令词 ----
    print("[2/5] 处理指令词数据 ...")
    base_by_cmd = {}
    for ci, word in enumerate(COMMANDS):
        base_by_cmd[ci] = []
        for vi, voice in enumerate(VOICES):
            raw = decode_any_16k(os.path.join(TMP, f"c{ci}_v{vi}.mp3"))
            clean = trim_silence(raw)
            base_by_cmd[ci].append((vi, clean))
            if vi == 0:
                fname = f"cmd_{ci}.wav"
                save_wav(os.path.join(AUDIO, fname), clean)
                demos[word] = fname
        for vi, clean in base_by_cmd[ci]:
            is_test = (VOICES[vi] == TEST_VOICE)
            variants = [clean] + [augment(clean, rng, k + vi) for k in range(7)]
            for v in variants:
                (Xte if is_test else Xtr).append(extract_command_feature(v))
                (yte if is_test else ytr).append(ci)

    # ---- B. ESC-50 真实笑声 / 哭声 ----
    print("[3/5] 处理 ESC-50 笑声与哭声 ...")
    rows = list(csv.DictReader(open(os.path.join(ESC_DIR, "esc50.csv"), encoding="utf-8")))
    cat_map = {"laughing": len(COMMANDS), "crying_baby": len(COMMANDS) + 1}
    esc_clean = {}
    for cat, ci in cat_map.items():
        sub = [r for r in rows if r["category"] == cat]
        esc_clean[cat] = []
        for r in sub:
            p = os.path.join(ESC_AUDIO, r["filename"])
            if not os.path.exists(p):
                continue
            x = trim_silence(decode_any_16k(p))
            if len(x) < int(0.4 * SR):
                continue
            esc_clean[cat].append((int(r["fold"]), r["filename"], x))
        print(f"  {cat}: {len(esc_clean[cat])} 条真实音频")

    for cat, ci in cat_map.items():
        items = esc_clean[cat]
        best = max(items, key=lambda t: float(np.mean(t[2] ** 2)))
        seg = pick_window(best[2], rng, 1.8, random_offset=False)
        seg = seg / (np.max(np.abs(seg)) + 1e-9) * 0.85
        label = CLASSES[ci]
        demo_name = f"cmd_{ci}.wav"
        save_wav(os.path.join(AUDIO, demo_name), seg)
        demos[label] = demo_name

        for fold, fname, x in items:
            is_test = (fold == TEST_FOLD)
            if is_test:
                v = pick_window(x, rng, 1.2, False)
                Xte.append(extract_command_feature(v))
                yte.append(ci)
                continue
            base_windows = [pick_window(x, rng, 1.2, True) for _ in range(3)]
            variants = []
            for k, bw in enumerate(base_windows):
                variants.append(bw)
                if k < 2:
                    variants.append(augment(bw, rng, k + fold))
            for v in variants[:2]:
                Xtr.append(extract_command_feature(v))
                ytr.append(ci)

    # ---- C. 真实音乐（文件级留出） ----
    music_files = collect_music_files()
    print(f"  音乐候选文件：{len(music_files)} 条")
    if not music_files:
        raise RuntimeError("没有找到音乐素材，请先运行 fetch_data.py")
    # 固定随机顺序，前 20% 文件保留为「没听过的歌」
    shuffled = list(music_files)
    rng.shuffle(shuffled)
    n_test_files = max(2, int(len(shuffled) * 0.20))
    test_files = set(shuffled[:n_test_files])
    train_files = shuffled[n_test_files:]
    print(f"  音乐按文件级划分：训练 {len(train_files)} 首，留出 {len(test_files)} 首")

    def music_windows(p, n):
        x = trim_silence(decode_any_16k(p))
        if len(x) < int(0.6 * SR):
            return []
        return [pick_window(x, rng, 1.2, True) for _ in range(n)]

    # 试听样例：从训练集中选一段 1.8 秒清晰片段（用独立 rng，不打乱主数据采样序列）
    rng_demo = np.random.default_rng(99)
    demo_seg = None
    for p in train_files:
        try:
            x = trim_silence(decode_any_16k(p))
            if len(x) >= int(1.8 * SR):
                demo_seg = pick_window(x, rng_demo, 1.8, False)
                break
        except Exception:
            continue
    if demo_seg is None:
        demo_seg = pick_window(trim_silence(decode_any_16k(train_files[0])), rng_demo, 1.8, False)
    demo_seg = demo_seg / (np.max(np.abs(demo_seg)) + 1e-9) * 0.8
    save_wav(os.path.join(AUDIO, f"cmd_{ci_music}.wav"), demo_seg)
    demos["音乐"] = f"cmd_{ci_music}.wav"

    n_tr_music = 0
    for p in train_files:
        for w in music_windows(p, 2):
            Xtr.append(extract_command_feature(w))
            ytr.append(ci_music)
            n_tr_music += 1
    n_te_music = 0
    for p in test_files:
        for w in music_windows(p, 1):
            Xte.append(extract_command_feature(w))
            yte.append(ci_music)
            n_te_music += 1
    Xtr, ytr = np.array(Xtr), np.array(ytr)
    Xte, yte = np.array(Xte), np.array(yte)
    print(f"  训练 {len(Xtr)} 条，测试 {len(Xte)} 条")
    for ci, c in enumerate(CLASSES):
        print(f"    {c}: train {int((ytr == ci).sum())} / test {int((yte == ci).sum())}")

    def cascade_probs(x):
        p_music = gate.predict_proba(x)[:, 1]
        p7 = voice.predict_proba(x)
        return np.column_stack([p7 * (1 - p_music[:, None]), p_music])

    def cascade_acc(x, y):
        return float(np.mean(np.argmax(cascade_probs(x), axis=1) == y))

    print("[4/5] 训练两级级联 MLP ...")
    # ---- 第一级：音乐门控（音乐 vs 其余全部） ----
    y_gate = (ytr == ci_music).astype(int)
    y_gate_te = (yte == ci_music).astype(int)
    g_idx = np.arange(len(ytr))
    # 浏览器 AudioContext 解码与 Python PyAV 解码存在细微数值差异，
    # 给门控训练集加 0.7 标准差的特征抖动，让边界平滑、不被微小差异翻转
    rng_gate = np.random.default_rng(0)
    Xg = np.concatenate([Xtr, Xtr + rng_gate.normal(0, 0.7, Xtr.shape)])
    yg2 = np.concatenate([y_gate, y_gate])
    gate = MLPClassifier([78, 8], n_classes=2, activation="relu", seed=0, l2=0.01)
    gate.fit(Xg, yg2, epochs=400, lr=0.003, optimizer="adam")
    print(f"  音乐门控 78->8->2（含抗扰动增强）: train acc={gate.accuracy(Xtr, y_gate):.4f}, "
          f"留出 acc={gate.accuracy(Xte, y_gate_te):.4f}")

    # ---- 第二级：7 类声音分类（不含音乐） ----
    # 笑声/哭声样本量只有指令词的三分之一，按 3 倍加权以平衡类别；L2=0.003 抑制过拟合
    v_idx = np.concatenate([
        np.flatnonzero(ytr == ci) if ci < len(COMMANDS) else np.repeat(np.flatnonzero(ytr == ci), 3)
        for ci in range(7)
    ])
    v_te = np.flatnonzero(yte != ci_music)
    voice = MLPClassifier([78, 64, 32], n_classes=7, activation="relu", seed=1, l2=0.003)
    voice.fit(Xtr[v_idx], ytr[v_idx], epochs=450, lr=0.003, optimizer="adam",
              X_val=Xte[v_te], y_val=yte[v_te])
    print(f"  声音分类 78->64->32->7: train acc={voice.accuracy(Xtr[v_idx], ytr[v_idx]):.4f}, "
          f"7类留出 acc={voice.accuracy(Xte[v_te], yte[v_te]):.4f}")

    train_acc = cascade_acc(Xtr, ytr)
    test_acc = cascade_acc(Xte, yte)
    print(f"  级联整体 train acc={train_acc:.4f}  held-out test acc={test_acc:.4f}")

    preds = np.argmax(cascade_probs(Xte), axis=1)
    for ci, c in enumerate(CLASSES):
        mask = (yte == ci)
        acc = float(np.mean(preds[mask] == ci)) if mask.any() else 0.0
        print(f"    {c}: {acc:.3f}")

    demo_probs = {}
    for ci, c in enumerate(CLASSES):
        sig = decode_any_16k(os.path.join(AUDIO, demos[c]))
        p = cascade_probs(extract_command_feature(sig).reshape(1, -1))[0]
        demo_probs[c] = [round(float(x), 5) for x in p]
        pred = CLASSES[int(np.argmax(p))]
        print(f"  demo /{c}/ -> /{pred}/ ({max(p):.4f})")

    print("[5/5] 导出 assets/model.json ...")
    n_fft = int(round(SR * FRAME_MS / 1000))
    payload = {
        "version": 5,
        "task": "sound-response-cascade-mlp",
        "classes": CLASSES,
        "demos": demos,
        "replies": {
            "笑声": {"mode": "joke", "jokes": JOKES, "tag": "◈ 回你一个冷笑话"},
            "哭声": {"mode": "comfort", "texts": COMFORTS, "tag": "◈ 温柔安慰"},
            "音乐": {"mode": "copy", "text": "检测到音乐，已把这段音频原样复制输出。", "tag": "◈ 原样复制输出"},
            "你好": {"mode": "text", "text": "你好呀，很高兴听见你～", "tone": "normal"},
            "开始": {"mode": "text", "text": "收到，开始啦！", "tone": "normal"},
            "停止": {"mode": "text", "text": "好，先停一下。", "tone": "normal"},
            "播放": {"mode": "text", "text": "这就播放～", "tone": "normal"},
            "暂停": {"mode": "text", "text": "已暂停，随时继续。", "tone": "normal"},
        },
        "params": {
            "sr": SR,
            "n_mfcc": N_MFCC,
            "n_filters": N_FILTERS,
            "frame_ms": FRAME_MS,
            "stride_ms": STRIDE_MS,
            "pre_emphasis": 0.97,
            "n_fft": n_fft,
            "frame_step": int(round(SR * STRIDE_MS / 1000)),
            "feature_dim": 78,
            "feature_mode": "halves+delta",
        },
        "arch": [78, 64, 32, len(CLASSES)],
        "activation": "relu",
        "weights": [
            {"W": w.tolist(), "b": b.ravel().tolist()}
            for w, b in zip(voice.W, voice.b)
        ],
        "stages": [
            {
                "name": "音乐门控",
                "classes": ["非音乐", "音乐"],
                "arch": [78, 8, 2],
                "weights": [{"W": w.tolist(), "b": b.ravel().tolist()} for w, b in zip(gate.W, gate.b)],
            },
            {
                "name": "声音分类",
                "classes": CLASSES[:7],
                "arch": [78, 64, 32, 7],
                "weights": [{"W": w.tolist(), "b": b.ravel().tolist()} for w, b in zip(voice.W, voice.b)],
            },
        ],
        "metrics": {
            "train_acc": round(train_acc, 4),
            "test_acc": round(test_acc, 4),
            "gate_train_acc": round(float(gate.accuracy(Xtr[g_idx], y_gate[g_idx])), 4),
            "voice_test_acc": round(float(voice.accuracy(Xte[v_te], yte[v_te])), 4),
            "n_train": len(Xtr),
            "n_test": len(Xte),
            "per_class_test": {c: round(float(np.mean(preds[yte == ci] == ci)), 4)
                               for ci, c in enumerate(CLASSES) if (yte == ci).any()},
        },
        "demo_probs": demo_probs,
    }
    out = os.path.join(ASSETS, "model.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"DONE -> {out} ({os.path.getsize(out)} bytes)")

    sig = decode_any_16k(os.path.join(AUDIO, demos["你好"]))
    verify = {
        "signal": [round(float(x), 8) for x in sig],
        "mel_filterbank": [[round(float(x), 8) for x in row] for row in mel_filterbank(n_fft, SR)],
        "mfcc_frames": [[round(float(x), 8) for x in row] for row in extract_mfcc_frames(sig)],
        "feature": [round(float(x), 8) for x in extract_command_feature(sig)],
        "probs": [round(float(x), 8) for x in cascade_probs(extract_command_feature(sig).reshape(1, -1))[0]],
    }
    with open(os.path.join(BASE, "_verify_data.json"), "w", encoding="utf-8") as f:
        json.dump(verify, f)


if __name__ == "__main__":
    main()
