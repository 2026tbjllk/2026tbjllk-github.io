"""
元音识别主实验
==============
流程：共振峰合成音频 → MFCC 特征 → 多分类 MLP(NumPy 从零 + PyTorch 对照)
      → 训练/测试划分 → 混淆矩阵 → 超参数实验 → 导出 PNG + JSON 供网页展示

说话人泛化：训练与测试用不同的随机种子，模拟"没听过的说话人"。
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vowel_synth import synthesize_vowel, VOWEL_LIST, save_wav, SR
from mfcc import extract_mfcc_frames, extract_feature
from mlp_multiclass import MLPClassifier
from mlp_torch_multi import MLPClassifierTorch, fit as torch_fit, predict as torch_predict

BASE = os.path.dirname(__file__)
ASSETS = os.path.join(BASE, "assets")
AUDIO = os.path.join(ASSETS, "audio")
os.makedirs(AUDIO, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#d8dee4", "axes.grid": True,
    "grid.color": "#eef1f4", "grid.linewidth": 0.8,
    "text.color": "#24292f", "axes.labelcolor": "#24292f",
    "xtick.color": "#57606a", "ytick.color": "#57606a",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
})
NP_C = "#2563eb"; PT_C = "#e0603a"
VOWEL_COLORS = ["#2563eb", "#16a34a", "#e0603a", "#8b5cf6", "#f59e0b"]


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS, name), dpi=130, bbox_inches="tight")
    plt.close()


def build_split(n_per_vowel=80):
    """生成训练/测试集：用不同 seed 段模拟不同说话人。"""
    Xtr, ytr, Xte, yte = [], [], [], []
    audio_demo = {}  # 每个元音存一条样例 wav 供网页播放
    idx = 0
    for vi, v in enumerate(VOWEL_LIST):
        for j in range(n_per_vowel):
            # 训练集 seed 段 0-3999，测试集 seed 段 10000+，基频/噪声因此不同
            tr = j < int(n_per_vowel * 0.7)
            seed = idx if tr else 10000 + idx
            y = synthesize_vowel(v, seed=seed)
            feat = extract_feature(y)
            if tr:
                Xtr.append(feat); ytr.append(vi)
            else:
                Xte.append(feat); yte.append(vi)
            # 保存第一条给网页试听
            if j == 0:
                fname = f"demo_{v}.wav"
                save_wav(os.path.join(AUDIO, fname), y)
                audio_demo[v] = fname
            idx += 1
    return (np.array(Xtr), np.array(ytr), np.array(Xte), np.array(yte), audio_demo)


def cm_figure(cm, title, fname):
    fig, ax = plt.subplots(figsize=(6, 5))
    return fig


def main():
    print("[1/6] building dataset ...")
    Xtr, ytr, Xte, yte, demos = build_split(n_per_vowel=80)
    print(f"  train {Xtr.shape}, test {Xte.shape}")

    # ---- 图1：音频波形 + 频谱 + MFCC（以 /a/ 为例，展示五个元音）----
    print("[2/6] signal visualization ...")
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    y = synthesize_vowel("a", seed=0)
    t = np.arange(len(y)) / SR
    axes[0].plot(t, y, color=NP_C, lw=0.8)
    axes[0].set_title("Waveform: vowel /a/ (0.45s)"); axes[0].set_ylabel("amplitude")
    axes[0].set_xlabel("time (s)")
    from scipy.fft import rfft, rfftfreq
    spec = np.abs(rfft(y)); freqs = rfftfreq(len(y), 1 / SR)
    axes[1].plot(freqs, 20 * np.log10(spec + 1e-10), color=PT_C, lw=0.8)
    axes[1].set_xlim(0, 3500); axes[1].set_title("Spectrum (formant peaks visible)")
    axes[1].set_xlabel("frequency (Hz)"); axes[1].set_ylabel("dB")
    mfcc = extract_mfcc_frames(y)
    im = axes[2].imshow(mfcc[:, :13].T, aspect="auto", cmap="viridis", origin="lower")
    axes[2].set_title("MFCC feature (13 coefficients x 43 frames)")
    axes[2].set_xlabel("frame"); axes[2].set_ylabel("MFCC")
    fig.colorbar(im, ax=axes[2], shrink=0.8)
    savefig("signal_mfcc.png")

    # ---- 图2：五个元音的 Mel 谱热力图（展示可分性）----
    print("[3/6] mel spectrogram per vowel ...")
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    for ax, v in zip(axes, VOWEL_LIST):
        yv = synthesize_vowel(v, seed=0)
        m = extract_mfcc_frames(yv)
        ax.imshow(m[:, :13].T, aspect="auto", cmap="viridis", origin="lower")
        ax.set_title(f"/{v}/"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("MFCC patterns of five vowels (each is distinguishable)", fontweight="bold")
    savefig("vowel_mfcc_compare.png")

    # ---- 训练：NumPy 从零 ----
    print("[4/6] train NumPy MLP ...")
    np_model = MLPClassifier([26, 48, 24], n_classes=5, activation="relu", seed=0)
    h_np = np_model.fit(Xtr, ytr, epochs=200, lr=0.005, optimizer="adam",
                        X_val=Xte, y_val=yte)
    np_pred = np_model.predict(Xte)
    np_acc = float((np_pred == yte).mean())

    # ---- 训练：PyTorch 对照 ----
    print("[5/6] train PyTorch MLP ...")
    pt_model = MLPClassifierTorch([26, 48, 24], 5, "relu", seed=0)
    h_pt = torch_fit(pt_model, Xtr, ytr, epochs=200, lr=0.005, optimizer="adam",
                     X_val=Xte, y_val=yte)
    pt_pred = torch_predict(pt_model, Xte)
    pt_acc = float((pt_pred == yte).mean())

    # ---- 训练曲线对照图 ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(*zip(*h_np["loss"]), label="NumPy", color=NP_C, lw=2)
    ax[0].plot(*zip(*h_pt["loss"]), label="PyTorch", color=PT_C, lw=2, ls="--")
    ax[0].set_title("Training Loss"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("CE loss"); ax[0].legend()
    ax[1].plot(*zip(*h_np["val_acc"]), label="NumPy val", color=NP_C, lw=2)
    ax[1].plot(*zip(*h_pt["val_acc"]), label="PyTorch val", color=PT_C, lw=2, ls="--")
    ax[1].set_title("Validation Accuracy"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].legend()
    savefig("train_curves.png")

    # ---- 混淆矩阵 ----
    print("[6/6] confusion matrix + export ...")
    cm = np.zeros((5, 5), dtype=int)
    for t, p in zip(yte, np_pred):
        cm[t, p] += 1
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels([f"/{v}/" for v in VOWEL_LIST])
    ax.set_yticklabels([f"/{v}/" for v in VOWEL_LIST])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion Matrix (NumPy, acc={np_acc:.1%})")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.5 else "#24292f", fontsize=13)
    fig.colorbar(im, ax=ax, shrink=0.8)
    savefig("confusion_matrix.png")

    # ---- 优化器对比（NumPy）----
    opt_hists = {}
    for opt in ["sgd", "momentum", "adam"]:
        m = MLPClassifier([26, 48, 24], 5, "relu", seed=0)
        h = m.fit(Xtr, ytr, epochs=200, lr=0.005, optimizer=opt, X_val=Xte, y_val=yte)
        opt_hists[opt] = h["val_acc"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for opt, color in [("sgd", "#8b5cf6"), ("momentum", "#0ea5e9"), ("adam", "#16a34a")]:
        ax.plot(*zip(*opt_hists[opt]), label=opt.upper(), color=color, lw=2)
    ax.set_title("Optimizer Comparison (val accuracy)"); ax.set_xlabel("epoch"); ax.set_ylabel("val acc"); ax.legend()
    savefig("optimizer_compare.png")

    # ---- 导出 JSON ----
    result = {
        "vowels": VOWEL_LIST,
        "demos": demos,
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "np_acc": round(np_acc, 4), "pt_acc": round(pt_acc, 4),
        "np_loss": h_np["loss"], "pt_loss": h_pt["loss"],
        "np_val_acc": h_np["val_acc"], "pt_val_acc": h_pt["val_acc"],
        "cm": cm.tolist(),
        "opt_val_acc": opt_hists,
        "f1_per_vowel": {},
    }
    # 每个元音的召回率
    for vi, v in enumerate(VOWEL_LIST):
        result["f1_per_vowel"][v] = round(float(cm[vi, vi] / max(cm[vi].sum(), 1)), 4)
    with open(os.path.join(ASSETS, "data.json"), "w", encoding="utf-8") as f:
        json.dump(result, f)

    print(f"RESULT NumPy acc={np_acc:.3f} PyTorch acc={pt_acc:.3f}")
    print("per-vowel recall:", result["f1_per_vowel"])
    print("DONE")


if __name__ == "__main__":
    main()
