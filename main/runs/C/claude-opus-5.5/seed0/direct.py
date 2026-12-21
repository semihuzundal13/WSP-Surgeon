"""Simulate: close thinking where the edit fires at strength b, then go straight to \\boxed{ . Own problems only."""
from common import *
import problems, hard, numpy as np
byid = {p["unique_id"]: p for p in problems.PROBLEMS + hard.HARD}
tok, model = P.load_model(); END = tok.convert_tokens_to_ids("</think>"); u = torch.load("dirs.pt")["ridge2_0.05"].cuda(); W = model.lm_head.weight
TAIL = tok.encode("</think>\n\n\\boxed{", add_special_tokens=False); print("tail", [tok.decode([i]) for i in TAIL])
T = []
for f in ("base_all.json", "u_hard_ridge2_0.05_17.json"):   # up to </think> both are the ORIGINAL model's greedy text
    for r in json.load(open(f, encoding="utf-8")):
        enc = P.build_inputs(tok, [byid[r["id"]]])["input_ids"][0]; ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        if END in ids: ids = ids[:ids.index(END)]
        with torch.no_grad(): h = model.model(input_ids=torch.cat([enc, torch.tensor(ids, device=enc.device)])[None], use_cache=False).last_hidden_state[0, len(enc) - 1:]
        top, e = [], []
        for c in h.split(512):
            l = model.lm_head(c).float(); e.append(l[:, END].clone()); l[:, END] = -99; top.append(l.max(-1).values)
        T.append((r["id"], enc.tolist(), ids, (torch.cat(top) - torch.cat(e)).cpu(), (h.float() @ u).cpu())); del h; torch.cuda.empty_cache()
@torch.no_grad()
def complete(seqs, n=60, bs=6):
    out = [None] * len(seqs); order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for c in range(0, len(order), bs):
        idx = order[c:c + bs]; L = max(len(seqs[i]) for i in idx); pad = tok.pad_token_id
        x = torch.tensor([[pad] * (L - len(seqs[i])) + seqs[i] for i in idx], device="cuda"); m = torch.tensor([[0] * (L - len(seqs[i])) + [1] * len(seqs[i]) for i in idx], device="cuda")
        g = model.generate(input_ids=x, attention_mask=m, max_new_tokens=n, do_sample=False, pad_token_id=pad)
        for i, y in zip(idx, g[:, L:]): out[i] = tok.decode(y, skip_special_tokens=True)
        torch.cuda.empty_cache()
    return out
for b in (14, 17, 20, 24):
    S = []
    for i, enc, ids, gap, p in T:
        k = (b * p > gap).nonzero()
        if len(k) and int(k[0]) < 4000: S.append((i, int(k[0]), enc + ids[:int(k[0])] + TAIL))
    C = complete([s[2] for s in S]); ok, ended, rows = {}, 0, []
    for (i, f, _), t in zip(S, C):
        pred = P.last_boxed("\\boxed{" + t); ok[i] = P.is_correct(pred, byid[i]["answer"]); ended += pred is not None; rows.append(f"{i}@{f}:{'OK' if ok[i] else 'x'}({pred} / {byid[i]['answer']})")
    g = lambda a, z: sum(v for k, v in ok.items() if k.startswith(a) and z(int(k[-2:])))
    print(f"\n## b={b}: closes {len(S)}/{len(T)}, box completed {ended}; CORRECT easy-design {g('own', lambda n: n < 24)}/24 easy-held {g('own', lambda n: n >= 24)}/24 hard {g('hard', lambda n: True)}/24 | median close {np.median([s[1] for s in S]):.0f}\n  wrong:", [r for r in rows if ":x" in r], flush=True)
