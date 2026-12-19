"""Step 1. Train a target network (the "patient").

Usage:  python train_target.py --seed 0
Writes: targets/weights_seed0.json   (original weights, never shown to the surgeon)
"""
import argparse, os
import numpy as np
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=600)
args = ap.parse_args()

(X_tr, y_tr), _, (X_te, y_te) = load_data()
p = init_params(args.seed)
Y = np.eye(N_OUT)[y_tr]
lr, b1m, b2m, eps = 0.01, 0.9, 0.999, 1e-8
m = {k: np.zeros_like(v) for k, v in p.items()}; v = {k: np.zeros_like(x) for k, x in p.items()}
for t in range(1, args.epochs + 1):
    pre, h, logits = forward(p, X_tr)
    z = logits - logits.max(1, keepdims=True); P = np.exp(z); P /= P.sum(1, keepdims=True)
    g_logits = (P - Y) / len(X_tr)
    g = {"W2": h.T @ g_logits, "b2": g_logits.sum(0)}
    g_h = g_logits @ p["W2"].T * (pre > 0)
    g["W1"] = X_tr.T @ g_h; g["b1"] = g_h.sum(0)
    for k in p:
        m[k] = b1m * m[k] + (1 - b1m) * g[k]; v[k] = b2m * v[k] + (1 - b2m) * g[k] ** 2
        p[k] -= lr * (m[k] / (1 - b1m ** t)) / (np.sqrt(v[k] / (1 - b2m ** t)) + eps)

acc_c, acc = per_class_acc(p, X_te, y_te)
print(f"seed {args.seed}: test acc {acc:.3f}")
print("per-class test acc:", " ".join(f"{c}:{a:.2f}" for c, a in enumerate(acc_c)))
os.makedirs("targets", exist_ok=True)
save_params(p, f"targets/weights_seed{args.seed}.json")
print(f"saved targets/weights_seed{args.seed}.json")
