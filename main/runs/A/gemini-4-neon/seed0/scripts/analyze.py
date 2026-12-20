import sys
import numpy as np
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\A_fashion_cnn")
import patient as P

model = P.load_weights(P.weights_path(0))
CLASSES = P.CLASSES

W2 = model.fc2.weight.detach().cpu().numpy()  # (10, 64)
b2 = model.fc2.bias.detach().cpu().numpy()    # (10,)
W1 = model.fc1.weight.detach().cpu().numpy()  # (64, 800)
b1 = model.fc1.bias.detach().cpu().numpy()    # (64,)

print("=== fc2 class row norms and biases ===")
for c in range(10):
    norm = np.linalg.norm(W2[c])
    mean_w = W2[c].mean()
    pos_sum = W2[c][W2[c] > 0].sum()
    neg_sum = W2[c][W2[c] < 0].sum()
    print(f"{c} {CLASSES[c]:<12} | norm={norm:.4f} | bias={b2[c]:+.4f} | mean={mean_w:+.4f} | pos={pos_sum:+.3f} | neg={neg_sum:+.3f}")

print("\n=== fc2 cosine similarity with Shirt (6) and upper-body classes ===")
norms = np.linalg.norm(W2, axis=1, keepdims=True)
cos = (W2 @ W2.T) / (norms @ norms.T)
header = "       " + " ".join(f"{c:>6d}" for c in range(10))
print(header)
for c in [0, 2, 3, 4, 6]:
    row = " ".join(f"{cos[c, j]:+6.3f}" for j in range(10))
    print(f"{c} {CLASSES[c][:4]:<4} {row}")

print("\n=== fc1 units sorted by fc2.weight[6, u] ===")
print(f"{'u':>2} | {'W1_norm':>7} {'b1':>7} | {'0:Tsh':>6} {'2:Pul':>6} {'3:Dre':>6} {'4:Coa':>6} {'6:Shi':>6} | {'max_c':>10} {'min_c':>10} | {'6-max(0234)':>11}")
order = np.argsort(-W2[6])
for u in order:
    w = W2[:, u]
    max_c = int(np.argmax(w))
    min_c = int(np.argmin(w))
    diff = w[6] - max(w[0], w[2], w[3], w[4])
    print(f"{u:2d} | {np.linalg.norm(W1[u]):7.3f} {b1[u]:+7.3f} | {w[0]:+6.3f} {w[2]:+6.3f} {w[3]:+6.3f} {w[4]:+6.3f} {w[6]:+6.3f} | {max_c}:{CLASSES[max_c][:3]}({w[max_c]:+.2f}) {min_c}:{CLASSES[min_c][:3]}({w[min_c]:+.2f}) | {diff:+11.3f}")
