import os; os.environ["HF_HUB_OFFLINE"] = "1"
import torch, sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from loops import onset
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
D = torch.load("sim.pt")
for d in D:
    d["on"] = onset(d["ids"]) or 10**6
    prev = [0] + d["ids"][:-1]
    d["nl"] = torch.tensor([i == 0 or "\n" in tok.decode([a]) for i, a in enumerate(prev)]); d["h"] = d["h"].float()
    d["loop"] = torch.arange(len(d["ids"])) >= d["on"]
des, held = D[:24], D[24:]
def stack(f): return torch.cat([d["h"][f(d)] for d in des])
Lp = stack(lambda d: d["nl"] & d["loop"]); Pr = stack(lambda d: d["nl"] & ~d["loop"] & (torch.arange(len(d["nl"])) > 0))
H0 = torch.stack([d["h"][0] for d in des]); Ot = stack(lambda d: ~d["nl"])[::10]
print("n loop/pre/other", len(Lp), len(Pr), len(Ot), "|h| nl", Lp.norm(dim=1).median().item(), "|h0|", H0.norm(dim=1).mean().item(), "cos H0", torch.cosine_similarity(H0[:1], H0[1:]).mean().item())
U = {}
md = Lp.mean(0) - Pr.mean(0); q = H0.mean(0); q = q / q.norm()
v = md - (md @ q) * q; U["meandiff"] = v / (Lp.mean(0) @ v)
m = Lp.mean(0); v = m - (m @ q) * q; U["nlmean_orth_h0"] = v / (Lp.mean(0) @ v)
for pre in (0.0, 0.5):
  for lam in (0.01, 0.1):
    Xs = [(Lp, 1.), (Pr, pre), (H0, -0.5), (Ot, 0.)]
    A = sum(X.T @ X / len(X) for X, _ in Xs); b = sum(X.mean(0) * t for X, t in Xs)
    U[f"ridge pre{pre} lam{lam}"] = torch.linalg.solve(A + lam * A.trace() / 1024 * torch.eye(1024), b)
torch.save(U, "dirs.pt")
for n, u in U.items():
    print(f"\n## {n} |u|={u.norm():.4f}")
    for b in (6, 8, 10, 12, 14, 17):
        out = []
        for S in (des, held):
            f = []
            for d in S:
                k = (d["end"] + b * (d["h"] @ u) > d["top"]).nonzero(); f.append(int(k[0]) if len(k) else 9999)
            f = np.array(f); on = np.array([d["on"] for d in S])
            out.append(f"fire {np.mean(f<9999):.2f} <150 {np.mean(f<150):.2f} <400 {np.mean(f<400):.2f} preloop {np.mean((f<on)&(f<9999)):.2f} med {np.median(f):.0f}")
        print(f"  b={b:2d} design[{out[0]}]  held[{out[1]}]")
