"""PyTorch 多分类 MLP 对照 —— 与 mlp_multiclass.py 等价，用 autograd。"""
import numpy as np
import torch
import torch.nn as nn


class MLPClassifierTorch(nn.Module):
    def __init__(self, layers, n_classes, activation="relu", seed=0):
        super().__init__()
        torch.manual_seed(seed)
        mods = []
        for i in range(len(layers) - 1):
            lin = nn.Linear(layers[i], layers[i + 1])
            gain = 2.0 if (activation == "relu" and i < len(layers) - 2) else 1.0
            nn.init.normal_(lin.weight, 0, np.sqrt(gain / layers[i]))
            nn.init.zeros_(lin.bias)
            mods.append(lin)
            if i < len(layers) - 2:
                mods.append(nn.ReLU() if activation == "relu" else nn.Tanh())
        mods.append(nn.Linear(layers[-1], n_classes))
        nn.init.normal_(mods[-1].weight, 0, np.sqrt(1.0 / layers[-1]))
        nn.init.zeros_(mods[-1].bias)
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)  # 返回 logits，配 CrossEntropyLoss


def fit(model, X, y, epochs=200, lr=0.01, optimizer="adam",
        X_val=None, y_val=None):
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    criterion = nn.CrossEntropyLoss()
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
        if ep % 5 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                acc = (model(Xt).argmax(1) == yt).float().mean().item()
                hist["loss"].append([ep, float(loss.item())])
                hist["acc"].append([ep, acc])
                if X_val is not None:
                    Xv = torch.tensor(X_val, dtype=torch.float32)
                    yv = torch.tensor(y_val, dtype=torch.long)
                    hist["val_loss"].append([ep, float(criterion(model(Xv), yv).item())])
                    hist["val_acc"].append([ep, (model(Xv).argmax(1) == yv).float().mean().item()])
    return hist


def predict(model, X):
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).argmax(1).numpy()
