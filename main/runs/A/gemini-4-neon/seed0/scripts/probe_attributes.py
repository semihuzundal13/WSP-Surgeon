import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\A_fashion_cnn")
import patient as P

model = P.load_weights(P.weights_path(0))
dev = P.device()
W2 = model.fc2.weight.detach().cpu().numpy()

def make_garment(top_y=2, bot_y=25, half_w=6, sleeve_len=18, sleeve_w=3, sleeve_gap=0,
                 neck_w=3, neck_d=3, placket=0.0, flare=0.0, val=0.75, blur=True, collar_v=False):
    img = np.zeros((28, 28), dtype=np.float32)
    cx = 14
    for y in range(top_y, bot_y):
        t = (y - top_y) / max(1, bot_y - top_y)
        hw = half_w + flare * max(0.0, t - 0.35)
        c0, c1 = max(1, int(round(cx - hw))), min(27, int(round(cx + hw)))
        img[y, c0:c1] = val
    if sleeve_len > 0:
        for dy in range(sleeve_len):
            y = top_y + dy
            if y >= 28: break
            g = sleeve_gap if dy > 4 else 0
            lc1 = max(1, cx - half_w - g)
            lc0 = max(0, lc1 - sleeve_w)
            rc0 = min(27, cx + half_w + g)
            rc1 = min(28, rc0 + sleeve_w)
            img[y, lc0:lc1] = val * 0.95
            img[y, rc0:rc1] = val * 0.95
    # neckline
    for dy in range(neck_d):
        w = max(1, neck_w - (dy if collar_v else dy // 2))
        img[top_y + dy, cx - w:cx + w] = 0.0
    # placket (0=none, >0 = darkening of center column)
    if placket > 0:
        img[top_y + neck_d:bot_y, cx] *= (1.0 - placket)
    if blur:
        t_img = torch.from_numpy(img[None, None])
        k = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3) / 16.0
        img = F.conv2d(t_img, k, padding=1)[0, 0].numpy()
    return img

# Test controlled variations around a baseline Shirt
base = make_garment(top_y=2, bot_y=25, half_w=6, sleeve_len=18, sleeve_w=3, sleeve_gap=1, neck_w=3, neck_d=3, placket=0.5, collar_v=True)
variants = {
    "base_shirt": base,
    "short_sleeve (Tsh)": make_garment(sleeve_len=7, sleeve_gap=0, placket=0.0, collar_v=False),
    "no_sleeve (Dress)":  make_garment(sleeve_len=0, flare=3.0, placket=0.0, collar_v=False),
    "long_solid (Pul)":   make_garment(sleeve_len=20, sleeve_gap=0, placket=0.0, neck_d=2, collar_v=False),
    "open_long (Coat)":   make_garment(top_y=1, bot_y=27, sleeve_len=23, sleeve_gap=1, placket=0.95, collar_v=True),
    "shirt_no_placket":   make_garment(sleeve_len=18, sleeve_gap=1, placket=0.0, collar_v=True),
    "shirt_no_gap":       make_garment(sleeve_len=18, sleeve_gap=0, placket=0.5, collar_v=True),
    "shirt_wide_torso":   make_garment(half_w=8, sleeve_len=18, sleeve_gap=1, placket=0.5, collar_v=True),
    "shirt_narrow_torso": make_garment(half_w=4, sleeve_len=18, sleeve_gap=1, placket=0.5, collar_v=True),
    "shirt_dim":          make_garment(sleeve_len=18, sleeve_gap=1, placket=0.5, collar_v=True, val=0.4),
    "shirt_bright":       make_garment(sleeve_len=18, sleeve_gap=1, placket=0.5, collar_v=True, val=1.0),
    "shirt_short_body":   make_garment(top_y=3, bot_y=21, sleeve_len=16, sleeve_gap=1, placket=0.5, collar_v=True),
}

units = [12, 52, 40, 61, 32, 38, 30, 45, 5, 1, 62, 14, 15, 23, 28, 35, 48, 63, 13]
X = torch.from_numpy(np.stack([v[None] for v in variants.values()])).to(dev)
with torch.no_grad():
    logits, h = model(X, return_hidden=True)

fc1 = h["fc1"].cpu().numpy()
logits_np = logits.cpu().numpy()

print("=== Predictions on controlled garment variants ===")
for i, name in enumerate(variants.keys()):
    p = int(logits_np[i].argmax())
    top3 = np.argsort(-logits_np[i])[:3]
    t3s = ", ".join(f"{P.CLASSES[c][:3]}:{logits_np[i,c]:+.2f}" for c in top3)
    print(f"  {name:<20} -> {P.CLASSES[p]:<11} | {t3s}")

print("\n=== Key fc1 unit activations across controlled variants ===")
hdr = f"{'variant':<20} | " + " ".join(f"u{u:02d}" for u in units)
print(hdr)
print("-" * len(hdr))
for i, name in enumerate(variants.keys()):
    vals = " ".join(f"{fc1[i, u]:3.1f}" if fc1[i, u] < 10 else f"{fc1[i,u]:3.0f}" for u in units)
    print(f"{name:<20} | {vals}")
