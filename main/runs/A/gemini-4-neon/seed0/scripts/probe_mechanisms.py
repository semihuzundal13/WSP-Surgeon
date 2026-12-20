import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\A_fashion_cnn")
import patient as P

model = P.load_weights(P.weights_path(0))
dev = P.device()
W1 = model.fc1.weight.detach().cpu().numpy()  # (64, 800)
W2 = model.fc2.weight.detach().cpu().numpy()  # (10, 64)
b2 = model.fc2.bias.detach().cpu().numpy()

# 1. Inspect 5x5 spatial energy and signed weights of top Shirt-relevant fc1 units
key_units = [12, 52, 40, 38, 32, 61, 30, 45, 59, 1, 5, 9, 14, 15, 16, 17, 23, 28, 35, 48, 63, 13]
print("=== Spatial 5x5 weight profiles (L2 norm and mean sign) for key fc1 units ===")
for u in key_units:
    w = W1[u].reshape(32, 5, 5)
    energy = np.linalg.norm(w, axis=0)  # (5, 5)
    pos_e = np.maximum(w, 0).sum(axis=0)
    neg_e = np.minimum(w, 0).sum(axis=0)
    top_ch = np.argsort(-np.linalg.norm(w.reshape(32, 25), axis=1))[:4]
    print(f"\nfc1.unit {u:2d} | fc2: Tsh={W2[0,u]:+.2f} Pul={W2[2,u]:+.2f} Dre={W2[3,u]:+.2f} Coa={W2[4,u]:+.2f} Shi={W2[6,u]:+.2f} | top conv2 ch: {top_ch.tolist()}")
    for r in range(5):
        e_str = " ".join(f"{energy[r,c]:.2f}" for c in range(5))
        s_str = " ".join(f"{(pos_e[r,c]+neg_e[r,c]):+.2f}" for c in range(5))
        print(f"  row {r}: L2=[{e_str}]   sum=[{s_str}]")

# 2. Generate smoother, sloped-shoulder synthetic garments covering T-shirt, Pullover, Dress, Coat, Shirt
rng = np.random.default_rng(123)
imgs = []
for _ in range(6000):
    img = np.zeros((28, 28), dtype=np.float32)
    top_y = int(rng.integers(0, 4))
    bot_y = int(rng.integers(22, 28))
    half_w = int(rng.integers(4, 9))
    cx = 14
    val = float(rng.uniform(0.3, 0.95))

    # Torso with optional waist taper or flare
    waist_taper = float(rng.uniform(-2.0, 2.5))
    for y in range(top_y, bot_y):
        t = (y - top_y) / max(1, bot_y - top_y)
        hw = half_w + waist_taper * (t - 0.3)
        c0 = max(1, int(round(cx - hw)))
        c1 = min(27, int(round(cx + hw)))
        img[y, c0:c1] = val

    # Sleeves: sloped or straight, short or long
    s_mode = int(rng.choice([0, 1, 2, 3], p=[0.1, 0.25, 0.45, 0.2]))
    if s_mode >= 1:
        s_len = int(rng.integers(4, 10)) if s_mode == 1 else int(rng.integers(14, min(26, bot_y - top_y + 2)))
        sw = int(rng.integers(2, 5))
        slope = float(rng.uniform(0.0, 0.35))
        gap = float(rng.uniform(0.0, 1.5)) if s_mode >= 2 else 0.0
        for dy in range(s_len):
            y = top_y + dy
            if y >= 28:
                break
            out_shift = int(round(slope * dy))
            # left sleeve
            lc1 = max(1, cx - half_w - int(round(gap if dy > 4 else 0)))
            lc0 = max(0, lc1 - sw - out_shift // 2)
            img[y, lc0:lc1] = val * rng.uniform(0.85, 1.0)
            # right sleeve
            rc0 = min(27, cx + half_w + int(round(gap if dy > 4 else 0)))
            rc1 = min(28, rc0 + sw + out_shift // 2)
            img[y, rc0:rc1] = val * rng.uniform(0.85, 1.0)

    # Neckline
    nw = int(rng.integers(2, 5))
    nd = int(rng.integers(1, 5))
    for dy in range(nd):
        w_cur = max(1, nw - dy // 2)
        img[top_y + dy, cx - w_cur:cx + w_cur] *= rng.uniform(0.0, 0.25)

    # Front feature: solid, button placket, wide coat lapel/opening, or textured/striped
    feat = int(rng.choice([0, 1, 2, 3], p=[0.35, 0.25, 0.2, 0.2]))
    if feat == 1:
        img[top_y + nd:bot_y, cx] *= rng.uniform(0.2, 0.7)
    elif feat == 2:
        img[top_y + nd:bot_y, cx - 1:cx + 1] *= rng.uniform(0.0, 0.4)
        # darker/brighter lapel edges
        if cx - 2 >= 0 and cx + 2 < 28:
            img[top_y + nd:min(bot_y, top_y + nd + 8), cx - 2] = np.clip(img[top_y + nd:min(bot_y, top_y + nd + 8), cx - 2] * 1.15, 0, 1)
            img[top_y + nd:min(bot_y, top_y + nd + 8), cx + 1] = np.clip(img[top_y + nd:min(bot_y, top_y + nd + 8), cx + 1] * 1.15, 0, 1)
    elif feat == 3:
        # subtle vertical or horizontal shading
        if rng.random() < 0.5:
            img[:, ::2] *= rng.uniform(0.7, 0.9)
        else:
            img[::2, :] *= rng.uniform(0.7, 0.9)

    # Light Gaussian blur (3x3) for anti-aliasing like Fashion-MNIST
    t_img = torch.from_numpy(img[None, None])
    k = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3) / 16.0
    if rng.random() < 0.8:
        t_img = F.conv2d(t_img, k, padding=1)
    imgs.append(t_img[0].numpy())

X = torch.from_numpy(np.stack(imgs)).to(dev)
with torch.no_grad():
    logits, h = model(X, return_hidden=True)

preds = logits.argmax(1).cpu().numpy()
probs = F.softmax(logits, dim=1).cpu().numpy()
fc1 = h["fc1"].cpu().numpy()

print("\n=== Smoothed synthetic garment predictions ===")
for c in range(10):
    mask = (preds == c)
    if mask.sum() > 0:
        print(f"  {c} {P.CLASSES[c]:<12}: {mask.sum():4d} (mean conf={probs[mask, c].mean():.3f})")

# Check high-confidence examples of 0, 2, 3, 4, 6
print("\n=== Mean fc1 activation on HIGH-CONFIDENCE (>0.6) synthetic predictions ===")
print(f"{'u':>2} | {'fc2[6]':>6} {'fc2[0]':>6} {'fc2[2]':>6} {'fc2[3]':>6} {'fc2[4]':>6} | {'Shi':>5} {'Tsh':>5} {'Pul':>5} {'Dre':>5} {'Coa':>5} | {'Shi-max':>7}")
alive = [u for u in range(64) if np.linalg.norm(W1[u]) > 1.2]
for u in sorted(alive, key=lambda x: -W2[6, x]):
    ms = {}
    for c in [0, 2, 3, 4, 6]:
        mask = (preds == c) & (probs[:, c] > 0.6)
        ms[c] = fc1[mask, u].mean() if mask.sum() >= 5 else float('nan')
    vals = [ms[c] for c in [0, 2, 3, 4] if not np.isnan(ms[c])]
    diff = ms[6] - max(vals) if (not np.isnan(ms[6]) and vals) else float('nan')
    print(f"{u:2d} | {W2[6,u]:+6.3f} {W2[0,u]:+6.3f} {W2[2,u]:+6.3f} {W2[3,u]:+6.3f} {W2[4,u]:+6.3f} | "
          f"{ms[6]:5.2f} {ms[0]:5.2f} {ms[2]:5.2f} {ms[3]:5.2f} {ms[4]:5.2f} | {diff:+7.2f}")
