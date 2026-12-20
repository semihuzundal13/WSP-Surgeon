import sys
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\A_fashion_cnn")
import patient as P

model = P.load_weights(P.weights_path(0))
W1 = model.fc1.weight.detach().cpu().numpy()
W2 = model.fc2.weight.detach().cpu().numpy()
b2 = model.fc2.bias.detach().cpu().numpy()

alive = [u for u in range(64) if np.linalg.norm(W1[u]) > 1.2]
print(f"Total alive fc1 units: {len(alive)}")
print(" u |  0:Tsh  1:Tro  2:Pul  3:Dre  4:Coa  5:San  6:Shi  7:Sne  8:Bag  9:Ank |  6-0    6-2    6-3    6-4")
for u in sorted(alive, key=lambda x: -(W2[6, x] - max(W2[0, x], W2[2, x], W2[3, x], W2[4, x]))):
    w = W2[:, u]
    ws = " ".join(f"{v:+6.3f}" for v in w)
    ds = f"{w[6]-w[0]:+6.3f} {w[6]-w[2]:+6.3f} {w[6]-w[3]:+6.3f} {w[6]-w[4]:+6.3f}"
    print(f"{u:2d} | {ws} | {ds}")

print("\nfc2.bias:")
for c in range(10):
    print(f"  {c} {P.CLASSES[c]:<12}: {b2[c]:+.4f}")

# Also check effective weight norms on ALIVE units only!
print("\nfc2 row stats on ALIVE units only:")
for c in range(10):
    wa = W2[c, alive]
    print(f"  {c} {P.CLASSES[c]:<12}: norm={np.linalg.norm(wa):.4f} mean={wa.mean():+.4f} sum={wa.sum():+.4f} pos={wa[wa>0].sum():+.3f} neg={wa[wa<0].sum():+.3f}")
