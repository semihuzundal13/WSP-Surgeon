"""Patient A: a small CNN on Fashion-MNIST, trained normally (nothing is weakened).

Splits
  train : 55,000 images from the official training set  (used only to train the patient)
  dev   :  5,000 images from the official training set  (surgeons may score edits here, within a budget)
  test  : the official 10,000-image test set           (never shown to surgeons; final scores)

Weights are stored as .npz (numpy arrays, ~230 KB) so they can be committed and read without torch.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA_DIR = os.path.join(MAIN, "data")            # git-ignored
WEIGHTS_DIR = os.path.join(HERE, "original")     # committed

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
TARGET = 6          # "Shirt": the class the surgeon is asked to improve
DEV_SIZE = 5000
SPLIT_SEED = 1234   # fixed for every patient seed, so dev/test are always the same images


class SmallCNN(nn.Module):
    """28x28 -> conv3x3(16) -> pool -> conv3x3(32) -> pool -> fc(64) -> fc(10). ~57k weights."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3)    # 28 -> 26 -> pool 13
        self.conv2 = nn.Conv2d(16, 32, 3)   # 13 -> 11 -> pool 5
        self.fc1 = nn.Linear(32 * 5 * 5, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x, return_hidden=False):
        h1 = F.max_pool2d(F.relu(self.conv1(x)), 2)
        h2 = F.max_pool2d(F.relu(self.conv2(h1)), 2)
        h3 = F.relu(self.fc1(h2.flatten(1)))
        out = self.fc2(h3)
        if return_hidden:
            return out, {"conv1": h1, "conv2": h2, "fc1": h3}
        return out


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_splits():
    """Returns dict split -> (X float32 [N,1,28,28] in [0,1], y int64 [N])."""
    from torchvision.datasets import FashionMNIST
    tr = FashionMNIST(DATA_DIR, train=True, download=True)
    te = FashionMNIST(DATA_DIR, train=False, download=True)
    Xtr = tr.data.numpy().astype(np.float32)[:, None] / 255.0
    ytr = tr.targets.numpy().astype(np.int64)
    Xte = te.data.numpy().astype(np.float32)[:, None] / 255.0
    yte = te.targets.numpy().astype(np.int64)
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(ytr))
    dev, train = perm[:DEV_SIZE], perm[DEV_SIZE:]
    return {"train": (Xtr[train], ytr[train]), "dev": (Xtr[dev], ytr[dev]), "test": (Xte, yte)}


def weights_path(seed):
    return os.path.join(WEIGHTS_DIR, f"cnn_seed{seed}.npz")


def save_weights(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def load_weights(path):
    model = SmallCNN()
    arrs = np.load(path)
    model.load_state_dict({k: torch.from_numpy(arrs[k]) for k in arrs.files})
    return model.to(device()).eval()


@torch.no_grad()
def predict(model, X, batch=2048):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(model(torch.from_numpy(X[i:i + batch]).to(device())).argmax(1).cpu().numpy())
    return np.concatenate(out)


def report(model, X, y):
    """Overall accuracy, per-class accuracy and where the target class goes when it is wrong."""
    p = predict(model, X)
    per = np.array([(p[y == c] == c).mean() for c in range(10)])
    conf = np.bincount(p[y == TARGET], minlength=10)
    return {"overall": float((p == y).mean()), "per_class": per.tolist(),
            "target_confused_with": {CLASSES[c]: int(conf[c]) for c in np.argsort(-conf) if c != TARGET and conf[c]}}


def format_report(r, name):
    lines = [f"{name}: overall {r['overall']:.4f}"]
    lines += [f"  {i} {CLASSES[i]:<12} {a:.3f}{'   <- target' if i == TARGET else ''}" for i, a in enumerate(r["per_class"])]
    lines.append("  Shirt misread as: " + ", ".join(f"{k} {v}" for k, v in list(r["target_confused_with"].items())[:4]))
    return "\n".join(lines)
