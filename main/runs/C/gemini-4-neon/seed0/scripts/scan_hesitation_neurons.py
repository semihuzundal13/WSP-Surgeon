"""Scan all 24*3584 MLP neurons for monosemantic hesitation / re-check / loop-trigger neurons."""
import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
import torch

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
import patient as P

tok, model = P.load_model()
W_U = model.lm_head.weight.detach().float()
norm_w = model.model.norm.weight.detach().float()

TARGETS = {
    "Wait": ["Wait", " Wait", "wait", " wait"],
    "Actually": ["Actually", " Actually"],
    "Hmm": ["Hmm", " Hmm", "Hold", " Hold"],
    "check": ["check", " check", "recheck", " verify", "double"],
    "again": ["again", " again"],
    "Oh": ["Oh", " Oh", "Ah", " Ah"],
    "indent4": ["    ", "   ", "       "],
    "think_end": ["</think>"],
}

target_vecs = {}
for name, words in TARGETS.items():
    ids = []
    for w in words:
        e = tok.encode(w, add_special_tokens=False)
        if len(e) == 1:
            ids.append(e[0])
    v = W_U[ids].mean(dim=0) * (1.0 + norm_w)
    target_vecs[name] = (v, ids)

for name, (v, ids) in target_vecs.items():
    best = []
    for li, layer in enumerate(model.model.layers):
        W_d = layer.mlp.down_proj.weight.detach().float()  # (1024, 3584)
        dots = v @ W_d  # (3584,)
        top_v, top_i = torch.topk(dots.abs(), 5)
        for av, idx in zip(top_v.tolist(), top_i.tolist()):
            best.append((av, dots[idx].item(), li, idx))
    best.sort(reverse=True)
    print(f"\n=== Top MLP neurons aligned with {name} (ids={ids}) ===")
    for av, val, li, idx in best[:6]:
        w_d = model.model.layers[li].mlp.down_proj.weight.detach().float()[:, idx]
        sc = W_U @ (w_d * (1.0 + norm_w))
        if val < 0:
            sc = -sc
        tp = torch.topk(sc, 5)
        toks = [(tok.decode([i]), round(x, 2)) for x, i in zip(tp.values.tolist(), tp.indices.tolist())]
        print(f"  L{li:02d}.mlp.{idx:4d} dot={val:+.3f} | aligned-sign top5: {toks}")
