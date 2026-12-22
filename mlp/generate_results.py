"""
主实验脚本：跑全套对比实验，导出图片与 JSON 数据供静态网页使用。
主题：MLP 如何通过反向传播"学习参数"，以及超参数/优化器对学习过程的影响。
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from datasets import make_moons, make_circles, make_xor
from mlp_numpy import MLPNumpy
from mlp_torch import MLPTorch, fit as torch_fit, predict as torch_predict

OUT = os.path.join(os.path.dirname(__file__), "assets")
os.makedirs(OUT, exist_ok=True)

# 浅色主题
plt.rcParams.update({
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#d8dee4", "axes.grid": True,
    "grid.color": "#eef1f4", "grid.linewidth": 0.8,
    "text.color": "#24292f", "axes.labelcolor": "#24292f",
    "xtick.color": "#57606a", "ytick.color": "#57606a",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
})

COLORS = {"numpy": "#2563eb", "torch": "#e0603a", "sgd": "#8b5cf6",
          "momentum": "#0ea5e9", "adam": "#16a34a"}


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=130, bbox_inches="tight")
    plt.close()


def to_xy(hist):
    return [[int(e), round(float(v), 6)] for e, v in hist]


# ============================================================
# 实验 1：NumPy vs PyTorch 对照（同一网络、同一数据）
# ============================================================
def exp_compare_framework():
    X, y = make_moons(300, seed=0)
    mnp = MLPNumpy([2, 8, 8, 1], "relu", seed=0)
    hnp = mnp.fit(X, y, epochs=300, lr=0.05, optimizer="adam")
    mpt = MLPTorch([2, 8, 8, 1], "relu", seed=0)
    hpt = torch_fit(mpt, X, y, epochs=300, lr=0.05, optimizer="adam")

    data = {
        "numpy_loss": to_xy(hnp["loss"]), "torch_loss": to_xy(hpt["loss"]),
        "numpy_acc": to_xy(hnp["acc"]), "torch_acc": to_xy(hpt["acc"]),
    }

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(*zip(*hnp["loss"]), label="NumPy (from scratch)", color=COLORS["numpy"], lw=2)
    ax[0].plot(*zip(*hpt["loss"]), label="PyTorch (autograd)", color=COLORS["torch"], lw=2, ls="--")
    ax[0].set_title("Training Loss"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("BCE loss")
    ax[0].legend();
    ax[1].plot(*zip(*hnp["acc"]), label="NumPy (from scratch)", color=COLORS["numpy"], lw=2)
    ax[1].plot(*zip(*hpt["acc"]), label="PyTorch (autograd)", color=COLORS["torch"], lw=2, ls="--")
    ax[1].set_title("Training Accuracy"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy")
    ax[1].legend()
    savefig("framework_compare.png")
    return data


# ============================================================
# 实验 2：三种优化器对比（收敛速度差异）
# ============================================================
def exp_optimizers():
    X, y = make_moons(300, seed=1)
    data = {}
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for opt, c in [("sgd", COLORS["sgd"]), ("momentum", COLORS["momentum"]), ("adam", COLORS["adam"])]:
        m = MLPNumpy([2, 8, 8, 1], "relu", seed=0)
        h = m.fit(X, y, epochs=300, lr=0.05, optimizer=opt)
        key = opt
        data[key] = to_xy(h["loss"])
        ax.plot(*zip(*h["loss"]), label=opt.upper(), color=c, lw=2)
    ax.set_title("Optimizer Comparison"); ax.set_xlabel("epoch"); ax.set_ylabel("BCE loss")
    ax.legend()
    savefig("optimizers.png")
    return data


# ============================================================
# 实验 3：学习率对比
# ============================================================
def exp_learning_rates():
    X, y = make_moons(300, seed=2)
    data = {}
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for lr, c in [(0.005, "#94a3b8"), (0.02, "#0ea5e9"), (0.08, "#f59e0b"), (0.4, "#dc2626")]:
        m = MLPNumpy([2, 8, 8, 1], "relu", seed=0)
        h = m.fit(X, y, epochs=300, lr=lr, optimizer="adam")
        data[str(lr)] = to_xy(h["loss"])
        ax.plot(*zip(*h["loss"]), label=f"lr={lr}", color=c, lw=2)
    ax.set_title("Learning Rate Comparison"); ax.set_xlabel("epoch"); ax.set_ylabel("BCE loss")
    ax.set_ylim(0, 0.8); ax.legend()
    savefig("learning_rates.png")
    return data


# ============================================================
# 实验 4：激活函数对比
# ============================================================
def exp_activations():
    X, y = make_moons(300, seed=3)
    data = {}
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    cmap = {"relu": "#2563eb", "tanh": "#16a34a", "sigmoid": "#e0603a"}
    for act in ["relu", "tanh", "sigmoid"]:
        m = MLPNumpy([2, 8, 8, 1], act, seed=0)
        h = m.fit(X, y, epochs=300, lr=0.05, optimizer="adam")
        data[act] = to_xy(h["loss"])
        ax.plot(*zip(*h["loss"]), label=act, color=cmap[act], lw=2)
    ax.set_title("Activation Function Comparison"); ax.set_xlabel("epoch"); ax.set_ylabel("BCE loss")
    ax.legend()
    savefig("activations.png")
    return data


# ============================================================
# 实验 5：决策边界演化 + 权重热力图（"参数学习"核心可视化）
# ============================================================
def exp_decision_boundary():
    X, y = make_moons(300, seed=0)
    snaps = [0, 1, 10, 50, 200]
    m = MLPNumpy([2, 8, 8, 1], "relu", seed=0)
    # 记录初始快照
    initial = m.snapshot()
    h = m.fit(X, y, epochs=200, lr=0.05, optimizer="adam", snapshot_epochs=snaps)
    snapshots = {0: initial, **h["snapshots"]}

    # 网格
    hgrid = 0.02
    x_min, x_max = X[:, 0].min() - 0.3, X[:, 0].max() + 0.3
    y_min, y_max = X[:, 1].min() - 0.3, X[:, 1].max() + 0.3
    xx, yy = np.meshgrid(np.arange(x_min, x_max, hgrid), np.arange(y_min, y_max, hgrid))
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    def predict_with_weights(model, snap, gx):
        W, b = snap["W"], snap["b"]
        a = gx
        for i in range(model.L):
            z = a @ W[i] + b[i]
            a = z if False else (1 / (1 + np.exp(-np.clip(z, -500, 500))) if i == model.L - 1
                                 else np.maximum(0, z))
        return a.ravel()

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.6))
    cmap_light = ListedColormap(["#dbeafe", "#fee2e2"])
    cmap_bold = ["#2563eb", "#dc2626"]
    for ax, ep in zip(axes, snaps):
        Z = predict_with_weights(m, snapshots[ep], grid).reshape(xx.shape)
        ax.contourf(xx, yy, Z, levels=[0, 0.5, 1], cmap=cmap_light, alpha=0.8)
        ax.contour(xx, yy, Z, levels=[0.5], colors="#111827", linewidths=1.2)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap=ListedColormap(cmap_bold),
                   edgecolors="white", linewidths=0.5, s=22)
        ax.set_title(f"epoch {ep}")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Decision Boundary Evolution (weights learned over time)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "decision_evolution.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # 权重热力图：初始 vs 训练后（第一隐藏层）
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, snap, title in zip(axes, [initial, snapshots[200]], ["Before training (random)", "After training (learned)"]):
        im = ax.imshow(snap["W"][0], cmap="RdBu_r", aspect="auto", vmin=-2, vmax=2)
        ax.set_title(title); ax.set_xlabel("neuron"); ax.set_ylabel("input dim")
    fig.colorbar(im, ax=axes, shrink=0.8, label="weight value")
    fig.suptitle("Weight Matrix W¹: Before vs After Learning", fontsize=13, fontweight="bold")
    savefig("weight_heatmap.png")

    return {"snapshots": snaps}


# ============================================================
# 实验 6：多数据集最终决策边界
# ============================================================
def exp_datasets():
    datasets = [("Moons", make_moons(300, seed=0)),
                ("Circles", make_circles(300, seed=0)),
                ("XOR", make_xor(400, seed=0))]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    cmap_light = ListedColormap(["#dbeafe", "#fee2e2"])
    cmap_bold = ["#2563eb", "#dc2626"]
    accs = {}
    for ax, (name, (X, y)) in zip(axes, datasets):
        m = MLPNumpy([2, 12, 12, 1], "relu", seed=0)
        m.fit(X, y, epochs=300, lr=0.05, optimizer="adam")
        accs[name] = round(float(m.accuracy(X, y)), 3)
        xx, yy = np.meshgrid(np.arange(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, 0.02),
                             np.arange(X[:, 1].min() - 0.2, X[:, 1].max() + 0.2, 0.02))
        grid = np.column_stack([xx.ravel(), yy.ravel()])
        # 复用 forward
        Z = m.forward(grid).reshape(xx.shape)
        ax.contourf(xx, yy, Z, levels=[0, 0.5, 1], cmap=cmap_light, alpha=0.8)
        ax.contour(xx, yy, Z, levels=[0.5], colors="#111827", linewidths=1)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap=ListedColormap(cmap_bold),
                   edgecolors="white", linewidths=0.5, s=20)
        ax.set_title(f"{name}  (acc={accs[name]:.1%})")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("MLP Decision Boundaries on Three Nonlinear Datasets", fontsize=13, fontweight="bold")
    savefig("datasets.png")
    return accs


# ============================================================
# 实验 7：L2 正则化效果（过拟合视角，可选 educational）
# ============================================================
def exp_regularization():
    rng = np.random.default_rng(5)
    X = rng.uniform(-1, 1, (60, 2))
    y = ((X[:, 0] ** 2 + X[:, 1] ** 2) > 0.5).astype(int)  # 圆形边界 + 噪声
    y[rng.choice(len(y), 8, replace=False)] ^= 1
    data = {}
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for l2, c in [(0.0, "#dc2626"), (0.001, "#f59e0b"), (0.01, "#16a34a")]:
        m = MLPNumpy([2, 16, 16, 1], "relu", seed=0, l2=l2)
        h = m.fit(X, y, epochs=300, lr=0.05, optimizer="adam")
        data[str(l2)] = to_xy(h["loss"])
        ax.plot(*zip(*h["loss"]), label=f"L2={l2}", color=c, lw=2)
    ax.set_title("Effect of L2 Regularization"); ax.set_xlabel("epoch"); ax.set_ylabel("loss")
    ax.legend()
    savefig("regularization.png")
    return data


def main():
    print("[1/7] framework comparison ...")
    d1 = exp_compare_framework()
    print("[2/7] optimizers ...")
    d2 = exp_optimizers()
    print("[3/7] learning rates ...")
    d3 = exp_learning_rates()
    print("[4/7] activations ...")
    d4 = exp_activations()
    print("[5/7] decision boundary + weight heatmap ...")
    d5 = exp_decision_boundary()
    print("[6/7] datasets ...")
    d6 = exp_datasets()
    print("[7/7] regularization ...")
    d7 = exp_regularization()

    result = {
        "framework": d1, "optimizers": d2, "lr": d3, "activations": d4,
        "boundary": d5, "datasets_acc": d6, "regularization": d7,
    }
    with open(os.path.join(OUT, "data.json"), "w", encoding="utf-8") as f:
        json.dump(result, f)
    print("DONE. saved to", OUT)


if __name__ == "__main__":
    main()
