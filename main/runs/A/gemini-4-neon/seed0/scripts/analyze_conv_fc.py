import sys
import numpy as np
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\A_fashion_cnn")
import patient as P

model = P.load_weights(P.weights_path(0))
dev = P.device()

# 1. Inspect conv1 and conv2 norms
c1w = model.conv1.weight.detach().cpu().numpy()  # (16, 1, 3, 3)
c1b = model.conv1.bias.detach().cpu().numpy()
c2w = model.conv2.weight.detach().cpu().numpy()  # (32, 16, 3, 3)
c2b = model.conv2.bias.detach().cpu().numpy()

print("=== conv1 filters (16 x 3x3) ===")
for i in range(16):
    f = c1w[i, 0]
    print(f"c1[{i:2d}] norm={np.linalg.norm(f):.3f} sum={f.sum():+.3f} b={c1b[i]:+.3f} | " +
          " / ".join(" ".join(f"{v:+.2f}" for v in row) for row in f))

print("\n=== conv2 filter norms ===")
c2_norms = np.linalg.norm(c2w.reshape(32, -1), axis=1)
for i in range(32):
    print(f"c2[{i:2d}] norm={c2_norms[i]:.3f} b={c2b[i]:+.3f} mean={c2w[i].mean():+.4f}", end="\n" if (i+1)%2==0 else "  |  ")

# 2. Check fc1 activations on a wide bank of synthetic inputs (uniform random, blobs, clothing silhouettes)
rng = np.random.default_rng(0)
imgs = []
# Random noise & smooth patterns
for _ in range(500):
    imgs.append(rng.uniform(0, 1, (1, 28, 28)).astype(np.float32))
# Synthetic geometric / clothing-like shapes
for _ in range(500):
    img = np.zeros((28, 28), dtype=np.float32)
    r0, r1 = sorted(rng.integers(0, 28, 2))
    c0, c1 = sorted(rng.integers(0, 28, 2))
    img[r0:r1+1, c0:c1+1] = rng.uniform(0.3, 1.0)
    # optional sleeves
    if rng.random() < 0.5:
        sr1 = min(28, r0 + rng.integers(5, 22))
        sc0 = max(0, c0 - rng.integers(2, 7))
        sc1 = min(28, c1 + rng.integers(2, 7))
        img[r0:sr1, sc0:c0] = rng.uniform(0.3, 1.0)
        img[r0:sr1, c1:sc1] = rng.uniform(0.3, 1.0)
    # optional collar notch
    if rng.random() < 0.5:
        img[r0:min(28, r0+4), 11:17] = 0.0
    imgs.append(img[None])

X_syn = torch.from_numpy(np.stack(imgs)).to(dev)
with torch.no_grad():
    logits, h = model(X_syn, return_hidden=True)

fc1_act = h["fc1"].cpu().numpy()  # (1000, 64)
W1 = model.fc1.weight.detach().cpu().numpy()
W2 = model.fc2.weight.detach().cpu().numpy()

alive = []
dead = []
for u in range(64):
    nz = (fc1_act[:, u] > 0).mean()
    mx = fc1_act[:, u].max()
    mn = fc1_act[:, u].mean()
    w1n = np.linalg.norm(W1[u])
    if w1n < 1.2:
        dead.append((u, w1n, nz, mn, mx))
    else:
        alive.append((u, w1n, nz, mn, mx))

print(f"\n=== fc1 alive ({len(alive)}) vs low-norm/dead ({len(dead)}) ===")
print("Low-norm units (W1_norm < 1.2):")
for u, w1n, nz, mn, mx in dead:
    print(f"  u={u:2d} W1_norm={w1n:.3f} frac>0={nz:.3f} mean={mn:.4f} max={mx:.4f} fc2[6]={W2[6,u]:+.3f}")

print("\nAlive units with lowest frac>0 or highest max:")
for u, w1n, nz, mn, mx in sorted(alive, key=lambda t: t[2])[:10]:
    print(f"  u={u:2d} W1_norm={w1n:.3f} frac>0={nz:.3f} mean={mn:.4f} max={mx:.4f} fc2[6]={W2[6,u]:+.3f}")
