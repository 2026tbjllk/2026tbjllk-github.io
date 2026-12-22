"""
多分类 MLP —— 纯 NumPy 从零实现
================================
与二分类版本的区别：
  输出层用 Softmax + 交叉熵（而非 Sigmoid + BCE）
  标签用 one-hot，梯度为 (probs - onehot) / m
  预测取 argmax

支持：He 初始化、ReLU/Tanh、SGD/Momentum/Adam、L2 正则、参数快照。
"""
import numpy as np


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)  # 数值稳定
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


class MLPClassifier:
    def __init__(self, layers, n_classes, activation="relu", seed=0, l2=0.0):
        rng = np.random.default_rng(seed)
        # layers 表示隐藏层，自动追加 n_classes 输出层（与 PyTorch 版一致）
        all_layers = list(layers) + [n_classes]
        self.layers = all_layers
        self.n_classes = n_classes
        self.L = len(all_layers) - 1
        self.l2 = l2
        self.act_name = activation
        self.W, self.b = [], []
        for i in range(self.L):
            fan_in = all_layers[i]
            is_output = (i == self.L - 1)
            scale = np.sqrt(1.0 / fan_in) if is_output else (
                np.sqrt(2.0 / fan_in) if activation == "relu" else np.sqrt(1.0 / fan_in))
            self.W.append(rng.normal(0, scale, (fan_in, all_layers[i + 1])))
            self.b.append(np.zeros((1, all_layers[i + 1])))
        self._init_opt()

    def _init_opt(self):
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def _act(self, z):
        if self.act_name == "relu":
            return np.maximum(0, z)
        return np.tanh(z)

    def _act_grad(self, z):
        if self.act_name == "relu":
            return (z > 0).astype(float)
        return 1 - np.tanh(z) ** 2

    def forward(self, X):
        self.Z, self.A = [], []
        a = X
        for i in range(self.L):
            z = a @ self.W[i] + self.b[i]
            self.Z.append(z)
            a = softmax(z) if i == self.L - 1 else self._act(z)
            self.A.append(a)
        return a

    def loss(self, X, y):
        p = np.clip(self.forward(X), 1e-12, 1.0)
        ce = -np.mean(np.log(p[np.arange(len(y)), y]))
        reg = 0.5 * self.l2 * sum(np.sum(w ** 2) for w in self.W) / len(X)
        return ce + reg

    def accuracy(self, X, y):
        return np.mean(np.argmax(self.forward(X), axis=1) == y)

    def backward(self, X, y, lr, optimizer="adam", beta1=0.9, beta2=0.999):
        m = len(X)
        onehot = np.eye(self.n_classes)[y]
        p = self.A[-1]
        dz = (p - onehot) / m
        dW, db = [None] * self.L, [None] * self.L
        eps = 1e-8
        self.t += 1

        for i in reversed(range(self.L)):
            a_prev = X if i == 0 else self.A[i - 1]
            dW[i] = a_prev.T @ dz + (self.l2 / m) * self.W[i]
            db[i] = np.sum(dz, axis=0, keepdims=True)
            if i > 0:
                da = dz @ self.W[i].T
                dz = da * self._act_grad(self.Z[i - 1])

        for i in range(self.L):
            if optimizer == "sgd":
                self.W[i] -= lr * dW[i]
                self.b[i] -= lr * db[i]
            elif optimizer == "momentum":
                self.mW[i] = 0.9 * self.mW[i] + lr * dW[i]
                self.mb[i] = 0.9 * self.mb[i] + lr * db[i]
                self.W[i] -= self.mW[i]
                self.b[i] -= self.mb[i]
            else:  # adam
                self.mW[i] = beta1 * self.mW[i] + (1 - beta1) * dW[i]
                self.vW[i] = beta2 * self.vW[i] + (1 - beta2) * dW[i] ** 2
                self.mb[i] = beta1 * self.mb[i] + (1 - beta1) * db[i]
                self.vb[i] = beta2 * self.vb[i] + (1 - beta2) * db[i] ** 2
                mW_hat = self.mW[i] / (1 - beta1 ** self.t)
                vW_hat = self.vW[i] / (1 - beta2 ** self.t)
                mb_hat = self.mb[i] / (1 - beta1 ** self.t)
                vb_hat = self.vb[i] / (1 - beta2 ** self.t)
                self.W[i] -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
                self.b[i] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

    def fit(self, X, y, epochs=200, lr=0.01, optimizer="adam",
            X_val=None, y_val=None, verbose=False):
        hist = {"loss": [], "acc": [], "val_loss": [], "val_acc": []}
        for ep in range(1, epochs + 1):
            self.forward(X)
            self.backward(X, y, lr, optimizer)
            if ep % 5 == 0 or ep == 1:
                hist["loss"].append([ep, float(self.loss(X, y))])
                hist["acc"].append([ep, float(self.accuracy(X, y))])
                if X_val is not None:
                    hist["val_loss"].append([ep, float(self.loss(X_val, y_val))])
                    hist["val_acc"].append([ep, float(self.accuracy(X_val, y_val))])
            if verbose and (ep % 40 == 0 or ep == 1):
                print(f"ep {ep:3d} loss={hist['loss'][-1][1]:.4f} acc={hist['acc'][-1][1]:.3f}")
        return hist

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def predict_proba(self, X):
        return self.forward(X)
