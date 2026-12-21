"""controls.py <direction> <b>: CPU-only checks for EXPLANATION.md on recorded ORIGINAL-model traces (sim.pt), held-out half reported separately."""
import os; os.environ["HF_HUB_OFFLINE"] = "1"
import sys, torch, numpy as np
from loops import onset
from transformers import AutoTokenizer
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B"); n, b = sys.argv[1], float(sys.argv[2])
u = torch.load("dirs.pt")[n].float(); D = torch.load("sim.pt")
for d in D:
    prev = [0] + d["ids"][:-1]; d["h"] = d["h"].float(); d["on"] = onset(d["ids"]) or 10**6
    d["nl"] = torch.tensor([i > 0 and "\n" in tok.decode([a]) for i, a in enumerate(prev)]); d["loop"] = torch.arange(len(prev)) >= d["on"]
def fire(S, v): return np.array([int(k[0]) if len(k := (d["end"] + d["h"] @ v > d["top"]).nonzero()) else 9999 for d in S])
g = torch.Generator().manual_seed(0)
for nm, S in (("design", D[:24]), ("held", D[24:])):
    print("==", nm)
    for lab, m in (("start", None), ("pre-loop newline", lambda d: d["nl"] & ~d["loop"]), ("loop newline", lambda d: d["nl"] & d["loop"]), ("non-newline", lambda d: ~d["nl"])):
        f = (lambda x, d: x[:1]) if m is None else (lambda x, d: x[m(d)])
        add = torch.cat([f(d["h"] @ (b * u), d) for d in S]); gap = torch.cat([f(d["top"] - d["end"], d) for d in S])
        print(f"  {lab:17s} n={len(add):6d} added logit mean {add.mean():6.2f}  original gap median {gap.median():6.2f}  </think> wins orig {(gap<0).float().mean():.4f} edited {(add>gap).float().mean():.4f}")
    rnd = []
    for _ in range(10):
        r = torch.randn(1024, generator=g); rnd.append(np.mean(fire(S, r / r.norm() * b * u.norm()) < 9999))
    for lab, v in (("edit", b * u), ("minus edit", -b * u), ("half", b * u / 2)): f = fire(S, v); print(f"  {lab}: fires {np.mean(f<9999):.2f} median {np.median(f):.0f}")
    print(f"  10 random directions, same norm: fires mean {np.mean(rnd):.2f} max {np.max(rnd):.2f}")
