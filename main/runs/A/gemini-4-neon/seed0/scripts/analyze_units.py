import sys
import numpy as np
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\A_fashion_cnn")
import patient as P

model = P.load_weights(P.weights_path(0))
dev = P.device()
W1 = model.fc1.weight.detach().cpu().numpy()  # (64, 800)
W2 = model.fc2.weight.detach().cpu().numpy()  # (10, 64)
b2 = model.fc2.bias.detach().cpu().numpy()

alive_units = [u for u in range(64) if np.linalg.norm(W1[u]) > 1.2]

# Generate a broad synthetic upper-body garment family (3000 images)
rng = np.random.default_rng(42)
imgs = []
meta = []
for _ in range(4000):
    img = np.zeros((28, 28), dtype=np.float32)
    top_y = int(rng.integers(1, 5))
    body_h = int(rng.integers(16, 27 - top_y))
    bot_y = min(27, top_y + body_h)
    half_w = int(rng.integers(4, 9))
    cx = 14 + int(rng.integers(-1, 2))
    val = float(rng.uniform(0.35, 1.0))

    # Torso
    c0, c1 = max(0, cx - half_w), min(28, cx + half_w)
    img[top_y:bot_y, c0:c1] = val

    # Optional flared skirt (dress-like)
    flare = int(rng.integers(0, 4)) if rng.random() < 0.25 else 0
    if flare > 0:
        for y in range(top_y + body_h // 2, bot_y):
            frac = (y - (top_y + body_h // 2)) / max(1, body_h // 2)
            ex = int(round(flare * frac))
            img[y, max(0, c0 - ex):min(28, c1 + ex)] = val

    # Sleeves: 0=none, 1=short, 2=long
    sleeve_type = int(rng.choice([0, 1, 2], p=[0.15, 0.35, 0.50]))
    sleeve_len = 0
    if sleeve_type == 1:
        sleeve_len = int(rng.integers(4, 10))
        sw = int(rng.integers(2, 5))
        img[top_y:min(28, top_y + sleeve_len), max(0, c0 - sw):c0] = val * rng.uniform(0.85, 1.0)
        img[top_y:min(28, top_y + sleeve_len), c1:min(28, c1 + sw)] = val * rng.uniform(0.85, 1.0)
    elif sleeve_type == 2:
        sleeve_len = int(rng.integers(14, min(25, body_h + 3)))
        sw = int(rng.integers(2, 5))
        # slight gap between sleeve and torso or attached
        gap = int(rng.choice([0, 1], p=[0.6, 0.4]))
        img[top_y:min(28, top_y + sleeve_len), max(0, c0 - sw - gap):max(0, c0 - gap)] = val * rng.uniform(0.85, 1.0)
        img[top_y:min(28, top_y + sleeve_len), min(28, c1 + gap):min(28, c1 + sw + gap)] = val * rng.uniform(0.85, 1.0)
        # shoulder join
        img[top_y:min(28, top_y + 4), max(0, c0 - sw - gap):min(28, c1 + sw + gap)] = val

    # Neckline / collar
    neck_w = int(rng.integers(2, 5))
    neck_d = int(rng.integers(1, 5))
    img[top_y:min(28, top_y + neck_d), max(0, cx - neck_w):min(28, cx + neck_w)] *= rng.uniform(0.0, 0.3)

    # Optional front placket / button line / open coat
    placket = int(rng.choice([0, 1, 2], p=[0.5, 0.3, 0.2]))
    if placket == 1:  # subtle dark line (shirt button placket)
        img[top_y + neck_d:bot_y, cx] *= rng.uniform(0.3, 0.75)
    elif placket == 2:  # wider dark gap (open coat)
        img[top_y + neck_d:bot_y, cx - 1:cx + 1] *= rng.uniform(0.0, 0.3)

    # Optional texture / noise
    if rng.random() < 0.4:
        img = np.clip(img + rng.normal(0, 0.06, img.shape).astype(np.float32), 0, 1) * (img > 0.05)

    imgs.append(img[None])
    meta.append((body_h, half_w, sleeve_type, sleeve_len, placket, flare))

X = torch.from_numpy(np.stack(imgs)).to(dev)
with torch.no_grad():
    logits, h = model(X, return_hidden=True)

preds = logits.argmax(1).cpu().numpy()
fc1 = h["fc1"].cpu().numpy()  # (4000, 64)
logits_np = logits.cpu().numpy()

print("=== Synthetic garment predictions ===")
for c in range(10):
    cnt = (preds == c).sum()
    if cnt > 0:
        print(f"  {c} {P.CLASSES[c]:<12}: {cnt}")

# For each alive unit, show mean activation on predicted Shirt vs predicted T-shirt, Pullover, Dress, Coat
print("\n=== Alive fc1 units: mean activation by predicted class (on synthetic garments) ===")
print(f"{'u':>2} | {'fc2[6]':>6} {'fc2[0]':>6} {'fc2[2]':>6} {'fc2[3]':>6} {'fc2[4]':>6} | {'m_Shi':>6} {'m_Tsh':>6} {'m_Pul':>6} {'m_Dre':>6} {'m_Coa':>6} | {'Shi-max0234':>11}")
rows = []
for u in alive_units:
    means = {}
    for c in [0, 2, 3, 4, 6]:
        mask = (preds == c)
        means[c] = fc1[mask, u].mean() if mask.sum() > 5 else 0.0
    diff_act = means[6] - max(means[0], means[2], means[3], means[4])
    rows.append((u, means, diff_act))

for u, m, da in sorted(rows, key=lambda r: -W2[6, r[0]]):
    print(f"{u:2d} | {W2[6,u]:+6.3f} {W2[0,u]:+6.3f} {W2[2,u]:+6.3f} {W2[3,u]:+6.3f} {W2[4,u]:+6.3f} | "
          f"{m[6]:6.2f} {m[0]:6.2f} {m[2]:6.2f} {m[3]:6.2f} {m[4]:6.2f} | {da:+11.2f}")
