"""
PyTorch 对照实现 — 与 mlp_numpy.py 等价的 MLP
用 nn.Module + autograd，聚焦“同样的网络，框架帮我们做了什么”
"""
import numpy as np
import torch
import torch.nn as nn


ACT = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
OPT = {"sgd": torch.optim.SGD, "momentum": torch.optim.SGD, "adam": torch.optim.Adam}


class MLPTorch(nn.Module):
    def __init__(self, layers, activation="relu", seed=0):
        super().__init__()
        torch.manual_seed(seed)
        mods = []
        for i in range(len(layers) - 1):
            lin = nn.Linear(layers[i], layers[i + 1])
            # 与 NumPy 实现对齐：隐藏层用 He 初始化，输出层用 Xavier
            gain = 2.0 if (activation == "relu" and i < len(layers) - 2) else 1.0
            nn.init.normal_(lin.weight, 0, np.sqrt(gain / layers[i]))
            nn.init.zeros_(lin.bias)
            mods.append(lin)
            if i < len(layers) - 2:
                mods.append(ACT[activation]())
        mods.append(nn.Sigmoid())
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


def fit(model, X, y, epochs=300, lr=0.05, optimizer="adam",
        X_val=None, y_val=None):
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)
    criterion = nn.BCELoss()
    if optimizer == "momentum":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)

    hist = {"loss": [], "acc": [], "val_loss": [], "val_acc": []}
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = criterion(model(Xt), yt)
        loss.backward()
        opt.step()
        if ep % 10 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                p = model(Xt)
                acc = ((p >= 0.5).float() == yt).float().mean().item()
                hist["loss"].append((ep, loss.item()))
                hist["acc"].append((ep, acc))
                if X_val is not None:
                    Xv = torch.tensor(X_val, dtype=torch.float32)
                    yv = torch.tensor(y_val.reshape(-1, 1), dtype=torch.float32)
                    vl = criterion(model(Xv), yv).item()
                    va = ((model(Xv) >= 0.5).float() == yv).float().mean().item()
                    hist["val_loss"].append((ep, vl))
                    hist["val_acc"].append((ep, va))
    return hist


def predict(model, X):
    with torch.no_grad():
        return (model(torch.tensor(X, dtype=torch.float32)) >= 0.5).numpy().astype(int).ravel()
