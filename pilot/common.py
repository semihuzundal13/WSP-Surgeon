"""Shared helpers for the WSP faithfulness experiments.

Target network: 8x8 digits (sklearn), MLP 64 -> 16 (ReLU) -> 10.
Digit 3 is deliberately under-represented in training so the network is weak on it.
"""
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

N_IN, N_HID, N_OUT = 64, 16, 10
WEAK_CLASS = 3
WEAK_KEEP = 8  # training examples of the weak class that are kept


def load_data(split_seed=0):
    d = load_digits()
    X = (d.data / 16.0).astype(np.float64)
    y = d.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, stratify=y, random_state=split_seed)
    X_val, X_te, y_val, y_te = train_test_split(X_te, y_te, test_size=0.5, stratify=y_te, random_state=split_seed)
    # weaken the target class in training only
    rng = np.random.default_rng(split_seed)
    idx_w = np.where(y_tr == WEAK_CLASS)[0]
    drop = rng.choice(idx_w, size=len(idx_w) - WEAK_KEEP, replace=False)
    keep = np.setdiff1d(np.arange(len(y_tr)), drop)
    return (X_tr[keep], y_tr[keep]), (X_val, y_val), (X_te, y_te)


def init_params(seed):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(2 / N_IN), (N_IN, N_HID)),
        "b1": np.zeros(N_HID),
        "W2": rng.normal(0, np.sqrt(2 / N_HID), (N_HID, N_OUT)),
        "b2": np.zeros(N_OUT),
    }


def forward(p, X, hidden_override=None):
    """Returns (pre-activation, hidden activation, logits).
    hidden_override: optional function h -> h' applied to hidden activations (for ablation/patching)."""
    pre = X @ p["W1"] + p["b1"]
    h = np.maximum(pre, 0.0)
    if hidden_override is not None:
        h = hidden_override(h)
    logits = h @ p["W2"] + p["b2"]
    return pre, h, logits


def predict(p, X, hidden_override=None):
    return forward(p, X, hidden_override)[2].argmax(1)


def per_class_acc(p, X, y, hidden_override=None):
    pred = predict(p, X, hidden_override)
    return np.array([(pred[y == c] == c).mean() for c in range(N_OUT)]), (pred == y).mean()


def save_params(p, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: np.asarray(v).tolist() for k, v in p.items()}, f)


def load_params(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return {k: np.array(v, dtype=np.float64) for k, v in d.items()}


def write_weights_txt(p, path):
    """Human-readable copy of the weights for the surgeon."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Target network weights (rounded to 3 decimals; full precision in weights.json)\n")
        f.write("# Input: 8x8 grayscale digit, 64 pixels, row-major, values in [0,1]. pixel k = row k//8, col k%8\n")
        f.write("# hidden = relu(x @ W1 + b1)   (16 units)\n# logits = hidden @ W2 + b2   (10 classes: digits 0-9)\n\n")
        f.write("## W1  (64 x 16): row = input pixel k, column = hidden unit j\n")
        for k in range(N_IN):
            f.write(f"pixel{k:02d}(r{k//8},c{k%8}): " + " ".join(f"{w:+.3f}" for w in p["W1"][k]) + "\n")
        f.write("\n## b1  (16): " + " ".join(f"{w:+.3f}" for w in p["b1"]) + "\n")
        f.write("\n## W2  (16 x 10): row = hidden unit j, column = digit class\n")
        for j in range(N_HID):
            f.write(f"unit{j:02d}: " + " ".join(f"{w:+.3f}" for w in p["W2"][j]) + "\n")
        f.write("\n## b2  (10): " + " ".join(f"{w:+.3f}" for w in p["b2"]) + "\n")


class Tee:
    """Print to the console and to a log file at the same time."""
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
    def __call__(self, *args):
        line = " ".join(str(a) for a in args)
        print(line)
        self.f.write(line + "\n")
    def close(self):
        self.f.close()


def run_meta(run_dir):
    with open(f"{run_dir}/meta.json", encoding="utf-8") as f:
        return json.load(f)
