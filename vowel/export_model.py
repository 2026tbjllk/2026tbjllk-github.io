"""
导出已训练 MLP 模型权重，供浏览器端离线推理
=============================================
与 run_experiment.py 使用完全相同的数据生成、MFCC 特征提取与训练参数，
保证网页端识别结果与 Python 训练结果一致。

运行：python export_model.py
输出：assets/model.json
"""
import json
import os
import numpy as np

from vowel_synth import synthesize_vowel, VOWEL_LIST, save_wav, SR
from mfcc import (extract_feature, extract_mfcc_frames, mel_filterbank,
                  SR, N_MFCC, N_FILTERS, FRAME_MS, STRIDE_MS)
from mlp_multiclass import MLPClassifier

BASE = os.path.dirname(__file__)
ASSETS = os.path.join(BASE, "assets")
AUDIO = os.path.join(ASSETS, "audio")


def build_split(n_per_vowel=80):
    """与 run_experiment.py 完全一致的训练/测试划分。"""
    Xtr, ytr, Xte, yte = [], [], [], []
    audio_demo = {}
    idx = 0
    for vi, v in enumerate(VOWEL_LIST):
        for j in range(n_per_vowel):
            tr = j < int(n_per_vowel * 0.7)
            seed = idx if tr else 10000 + idx
            y = synthesize_vowel(v, seed=seed)
            feat = extract_feature(y)
            if tr:
                Xtr.append(feat); ytr.append(vi)
            else:
                Xte.append(feat); yte.append(vi)
            if j == 0:
                fname = f"demo_{v}.wav"
                save_wav(os.path.join(AUDIO, fname), y)
                audio_demo[v] = fname
            idx += 1
    return np.array(Xtr), np.array(ytr), np.array(Xte), np.array(yte), audio_demo


def main():
    print("[1/3] 构建数据集 ...")
    Xtr, ytr, Xte, yte, demos = build_split()

    print("[2/3] 训练 MLP（26 -> 48 -> 24 -> 5）...")
    model = MLPClassifier([26, 48, 24], n_classes=5, activation="relu", seed=0)
    model.fit(Xtr, ytr, epochs=200, lr=0.005, optimizer="adam",
              X_val=Xte, y_val=yte)
    train_acc = float(model.accuracy(Xtr, ytr))
    test_acc = float(model.accuracy(Xte, yte))
    print(f"  train acc={train_acc:.4f}  test acc={test_acc:.4f}")

    # 验证模型在五个 demo 样例上的输出
    demo_probs = {}
    for v in VOWEL_LIST:
        y = synthesize_vowel(v, seed=0)
        p = model.predict_proba(extract_feature(y).reshape(1, -1))[0]
        demo_probs[v] = [round(float(x), 5) for x in p]
        print(f"  demo /{v}/ -> /{VOWEL_LIST[int(np.argmax(p))]}/ "
              f"({max(p):.4f})")

    print("[3/3] 导出 assets/model.json ...")
    n_fft = int(round(SR * FRAME_MS / 1000))
    payload = {
        "version": 1,
        "classes": list(VOWEL_LIST),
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
        },
        "arch": [26, 48, 24, 5],
        "activation": "relu",
        "weights": [
            {"W": w.tolist(), "b": b.ravel().tolist()}
            for w, b in zip(model.W, model.b)
        ],
        "metrics": {
            "train_acc": round(train_acc, 4),
            "test_acc": round(test_acc, 4),
        },
        "demo_probs": demo_probs,
    }
    out = os.path.join(ASSETS, "model.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"DONE -> {out} ({os.path.getsize(out)} bytes)")

    # 导出供 JS 一致性校验的参考数据（临时文件，验证后可删）
    v = "a"
    sig = synthesize_vowel(v, seed=0)
    fb = mel_filterbank(n_fft, SR)
    mfcc_frames = extract_mfcc_frames(sig)
    feat = extract_feature(sig)
    probs = model.predict_proba(feat.reshape(1, -1))[0]
    verify = {
        "vowel": v,
        "signal": [round(float(x), 8) for x in sig],
        "mel_filterbank": [[round(float(x), 8) for x in row] for row in fb],
        "mfcc_frames": [[round(float(x), 8) for x in row] for row in mfcc_frames],
        "feature": [round(float(x), 8) for x in feat],
        "probs": [round(float(x), 8) for x in probs],
    }
    with open(os.path.join(BASE, "_verify_data.json"), "w", encoding="utf-8") as f:
        json.dump(verify, f)


if __name__ == "__main__":
    main()
