"""CPU only: for recorded original traces, where does the edit come closest to closing, and which loops does it miss?"""
import os; os.environ["HF_HUB_OFFLINE"] = "1"
import sys, torch, numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from loops import onset
from transformers import AutoTokenizer
torch.set_num_threads(3)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B"); u = torch.load("dirs.pt")["ridge2_0.05"].float(); D = torch.load("sim.pt")
for b in (17, 20, 24):
    delay, miss = [], []
    for d in D:
        on = onset(d["ids"]); m = d["end"] + b * (d["h"].float() @ u) - d["top"]; k = (m > 0).nonzero()
        f = int(k[0]) if len(k) else None
        if on is not None: delay.append((f if f is not None else 4096) - on)
        if f is None or f > 2500: miss.append((d, m, f, on))
    print(f"\n### b={b}: late/missed {len(miss)}/48; tokens from loop onset to firing: quartiles {np.quantile(delay, [.25, .5, .75])}")
    if b == 17:
        for d, m, f, on in miss:
            s = on if on is not None else 1500; j = s + int(m[s:].argmax()); tail = d["ids"][-200:]
            nl = sum("\n" in tok.decode([t]) for t in tail)
            print(d["id"], "fire", f, "onset", on, "best margin after onset %.1f" % m[s:].max().item(), "newlines in last 200:", nl, "| best at", repr(tok.decode(d["ids"][max(0, j - 12):j])), "| tail", repr(tok.decode(tail[-30:])))
