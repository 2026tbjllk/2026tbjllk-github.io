"""
从零实现的多层感知机 (MLP) — 纯 NumPy，无框架
包含：前向传播、反向传播、参数初始化、SGD/Momentum/Adam 优化器、
      BCE 损失、L2 正则、参数快照记录（用于可视化训练过程中权重的变化）
"""
import numpy as np


# ---------------- 激活函数及其导数 ----------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def sigmoid_grad(a):
    # a 是激活后的值
    return a * (1.0 - a)


def relu(z):
    return np.maximum(0.0, z)


def relu_grad(z):
    return (z > 0).astype(float)


def tanh(z):
    return np.tanh(z)


def tanh_grad(a):
    return 1.0 - a ** 2


ACT = {
    "sigmoid": (sigmoid, sigmoid_grad),
    "relu": (relu, relu_grad),
    "tanh": (tanh, tanh_grad),
}


class MLPNumpy:
    def __init__(self, layers, activation="relu", seed=0, l2=0.0):
        """
        layers: 每层神经元数，例如 [2, 8, 8, 1]
        """
        rng = np.random.default_rng(seed)
        self.layers = layers
        self.L = len(layers) - 1
        self.l2 = l2
        self.act_name = activation
        self.act, self.act_grad = ACT[activation]

        self.W, self.b = [], []
        for i in range(self.L):
            fan_in, fan_out = layers[i], layers[i + 1]
            # He / Xavier 初始化
            if activation == "relu":
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(1.0 / fan_in)
            self.W.append(rng.normal(0, scale, (fan_in, fan_out)))
            self.b.append(np.zeros((1, fan_out)))

        # 优化器状态
        self._init_optimizer_state()

    def _init_optimizer_state(self):
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    # ---------------- 前向传播 ----------------
    def forward(self, X):
        self.Z, self.A = [], []
        a = X
        for i in range(self.L):
            z = a @ self.W[i] + self.b[i]
            self.Z.append(z)
            if i == self.L - 1:
                a = sigmoid(z)          # 输出层 sigmoid -> 二分类概率
            else:
                a = self.act(z)
            self.A.append(a)
        return a

    # ---------------- 损失 ----------------
    def loss(self, X, y):
        p = np.clip(self.forward(X), 1e-9, 1 - 1e-9)
        yy = y.reshape(-1, 1)
        bce = -np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p))
        reg = 0.5 * self.l2 * sum(np.sum(w ** 2) for w in self.W) / len(X)
        return bce + reg

    def accuracy(self, X, y):
        return np.mean((self.forward(X) >= 0.5).astype(int).ravel() == y.ravel())

    # ---------------- 反向传播 ----------------
    def backward(self, X, y, lr, optimizer="sgd", beta1=0.9, beta2=0.999):
        m = len(X)
        p = self.A[-1]
        # 输出层梯度（sigmoid + BCE 的简洁导数）
        dz = (p - y.reshape(-1, 1)) / m
        dW, db = [None] * self.L, [None] * self.L

        # 从后往前
        for i in reversed(range(self.L)):
            a_prev = X if i == 0 else self.A[i - 1]
            dW[i] = a_prev.T @ dz + (self.l2 / m) * self.W[i]
            db[i] = np.sum(dz, axis=0, keepdims=True)
            if i > 0:
                # 隐藏层梯度：上游梯度 * 激活函数导数（在 z 上求）
                da = dz @ self.W[i].T
                z_prev = self.Z[i - 1]
                dz = da * self._act_grad_on_z(z_prev)

        self.t += 1
        self._update_params(dW, db, lr, optimizer, beta1, beta2)

    def _act_grad_on_z(self, z):
        if self.act_name == "relu":
            return relu_grad(z)
        if self.act_name == "tanh":
            return 1.0 - np.tanh(z) ** 2
        return sigmoid_grad(sigmoid(z))

    def _update_params(self, dW, db, lr, optimizer, beta1, beta2):
        eps = 1e-8
        for i in range(self.L):
            if optimizer == "sgd":
                self.W[i] -= lr * dW[i]
                self.b[i] -= lr * db[i]
            elif optimizer == "momentum":
                self.mW[i] = 0.9 * self.mW[i] + lr * dW[i]
                self.mb[i] = 0.9 * self.mb[i] + lr * db[i]
                self.W[i] -= self.mW[i]
                self.b[i] -= self.mb[i]
            elif optimizer == "adam":
                self.mW[i] = beta1 * self.mW[i] + (1 - beta1) * dW[i]
                self.vW[i] = beta2 * self.vW[i] + (1 - beta2) * (dW[i] ** 2)
                self.mb[i] = beta1 * self.mb[i] + (1 - beta1) * db[i]
                self.vb[i] = beta2 * self.vb[i] + (1 - beta2) * (db[i] ** 2)
                mhatW = self.mW[i] / (1 - beta1 ** self.t)
                vhatW = self.vW[i] / (1 - beta2 ** self.t)
                mhatb = self.mb[i] / (1 - beta1 ** self.t)
                vhatb = self.vb[i] / (1 - beta2 ** self.t)
                self.W[i] -= lr * mhatW / (np.sqrt(vhatW) + eps)
                self.b[i] -= lr * mhatb / (np.sqrt(vhatb) + eps)

    # ---------------- 参数快照 ----------------
    def snapshot(self):
        return {"W": [w.copy() for w in self.W], "b": [b.copy() for b in self.b]}

    # ---------------- 训练 ----------------
    def fit(self, X, y, epochs=300, lr=0.05, optimizer="sgd",
            X_val=None, y_val=None, snapshot_epochs=None, verbose=False):
        history = {"loss": [], "acc": [], "val_loss": [], "val_acc": [], "snapshots": {}}
        snapshot_epochs = set(snapshot_epochs or [])
        for ep in range(1, epochs + 1):
            self.forward(X)
            self.backward(X, y, lr, optimizer)
            if ep % 10 == 0 or ep == 1:
                history["loss"].append((ep, self.loss(X, y)))
                history["acc"].append((ep, self.accuracy(X, y)))
                if X_val is not None:
                    history["val_loss"].append((ep, self.loss(X_val, y_val)))
                    history["val_acc"].append((ep, self.accuracy(X_val, y_val)))
            if ep in snapshot_epochs:
                history["snapshots"][ep] = self.snapshot()
            if verbose and (ep % 50 == 0 or ep == 1):
                print(f"epoch {ep:4d} loss={history['loss'][-1][1]:.4f} acc={history['acc'][-1][1]:.3f}")
        return history

    def predict(self, X):
        return (self.forward(X) >= 0.5).astype(int).ravel()
